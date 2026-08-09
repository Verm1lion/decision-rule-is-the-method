"""EXP-03 carrier: EfficientAD-small via anomalib, wrapped in the WS-1 interface.

Pre-registration (experiments/EXP-03.md, frozen 2026-08-05): anomalib's EfficientAD
(small) with its DEFAULT training recipe untouched, seed 42; the model trains and scores
at its own standard resolution and the anomaly map is bilinearly upsampled to the
requested native evaluation size in `score()`. D-066 records why the model's built-in
global-affine normalisation does not confound the rules under test (it is
decision-neutral -- the B3 self-check argument).

Interface matches src/carrier.py and src/carriers_ws1.py: `fit(paths) -> dict`,
`score(paths, out_hw) -> iterator of float32 maps`, `auto_batch() -> int`, so
experiments/run_shootout.py drives it unchanged and every metric/bootstrap/coverage
number is produced by the same measurement code (D-053 pattern).

Dependency: anomalib (version pinned by the Colab package; recorded into fit()'s info
dict so the artefact carries it). Training downloads the pretrained teacher weights and
the ImageNette penalty set on first use -- both cached under ~/.cache / anomalib.
"""

from __future__ import annotations

import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


@dataclass
class EffAdConfig:
    seed: int = 42
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    smooth_sigma: float = 4.0          # same post-smoothing family as the other carriers
    # Model size, optimiser and augmentation stay exactly as anomalib ships them
    # (pre-registration). TRAINING LENGTH is set explicitly to EfficientAD's PUBLISHED
    # budget -- 70,000 iterations, verified in the paper's own Algorithm 1
    # ("for iteration = 1, . . . ,70 000 do", refs/pdf/2303.14535.pdf) -- because
    # anomalib 2.6.0's EfficientAd declares no training length at all
    # (trainer_arguments == {"num_sanity_val_steps": 0}), so an unspecified run inherits
    # LIGHTNING's generic max_epochs=1000: 291 train images gave 291,000 steps on `vial`,
    # 4x the published recipe and infeasible across seven objects. D-067 records this.
    max_steps: int = int(os.environ.get("EXP3_MAX_STEPS", "70000"))
    # Dataloader workers: 0 on Windows (worker crashes), parallel elsewhere -- pure
    # throughput, no effect on the recipe. Colab decodes 2-5 MP PNGs per step, so
    # single-process loading was the measured bottleneck (3.3 vs 13 steps/s).
    num_workers: int = int(os.environ.get(
        "EXP3_NUM_WORKERS", "0" if os.name == "nt" else "4"))


class EfficientAdCarrier:
    """Train-per-object EfficientAD-S; score() emits maps at the requested eval size."""

    def __init__(self, cfg: EffAdConfig):
        self.cfg = cfg
        self._model = None
        self._engine = None
        self._fit_seconds = None
        self._anomalib_version = None

    # ------------------------------------------------------------------ fit
    def fit(self, train_paths) -> dict:
        import anomalib
        from anomalib.data import Folder
        from anomalib.engine import Engine
        from anomalib.models import EfficientAd
        from lightning.pytorch import seed_everything

        self._anomalib_version = getattr(anomalib, "__version__", "unknown")
        seed_everything(self.cfg.seed, workers=True)

        # anomalib's Folder datamodule wants a directory tree. EfficientAD's recipe
        # quantile-normalises on a VALIDATION set at the end of fit, so one is required:
        # we hand it the benchmark's own defect-free validation/good split as
        # normal_test_dir (ValSplitMode.FROM_TEST then carves the val set from it),
        # which keeps train/good purely for training -- and matches how every other
        # carrier in this study calibrates on validation/good only.
        train_dir = Path(train_paths[0]).parent          # .../<obj>/train/good
        obj_root = train_dir.parent.parent               # .../<obj>
        val_dir = obj_root / "validation" / "good"
        dm = Folder(
            name="exp3",
            root=None,                    # absolute dirs below; a root would be re-joined
            normal_dir=str(train_dir),
            normal_test_dir=str(val_dir),
            train_batch_size=1,          # EfficientAD's recipe trains at batch size 1
            eval_batch_size=1,
            num_workers=self.cfg.num_workers,
            seed=self.cfg.seed,
        )
        self._model = EfficientAd()      # small is the default model size

        # Disconnect insurance (Mert, 2026-08-05): if EXP3_CKPT_DIR is set (the Colab
        # notebook points it at Drive), training checkpoints land there every 15 minutes
        # and an existing last.ckpt resumes automatically. Worst-case loss on a dropped
        # session is one checkpoint interval instead of the whole per-object training.
        # Resumption is RECORDED into the artefact (resumed_from_checkpoint) -- a resumed
        # run's dataloader stream differs from an uninterrupted seed-42 run, and the
        # paper can say so per object if it matters.
        import os
        callbacks, ckpt_path, resumed = [], None, False

        # Clean progress instead of Lightning's bar spam (Mert, 2026-08-05): one
        # greppable line every N steps; the Colab cell filter shows exactly these.
        every = int(os.environ.get("EXP3_PROGRESS_EVERY", "2000"))
        max_steps = self.cfg.max_steps
        if every > 0:
            from lightning.pytorch.callbacks import Callback

            class _Progress(Callback):
                def on_train_batch_end(self, trainer, *a, **k):
                    s = trainer.global_step
                    if s and s % every == 0:
                        m = max_steps if max_steps and max_steps > 0 else None
                        pct = f" ({100*s/m:.0f}%)" if m else ""
                        print(f"EXP3-PROGRESS step {s}" + (f"/{m}" if m else "") + pct,
                              flush=True)
            callbacks.append(_Progress())

        ckpt_dir = os.environ.get("EXP3_CKPT_DIR")
        if ckpt_dir:
            from datetime import timedelta
            from lightning.pytorch.callbacks import ModelCheckpoint
            Path(ckpt_dir).mkdir(parents=True, exist_ok=True)
            callbacks.append(ModelCheckpoint(
                dirpath=ckpt_dir, filename="exp3", save_last=True, save_top_k=0,
                train_time_interval=timedelta(minutes=15)))
            last = Path(ckpt_dir) / "last.ckpt"
            if last.exists():
                ckpt_path, resumed = str(last), True

        t0 = time.time()
        self._engine = Engine(
            accelerator="gpu" if self.cfg.device == "cuda" else "cpu",
            devices=1,
            logger=False,
            callbacks=callbacks,
            max_steps=self.cfg.max_steps,     # published budget, see EffAdConfig / D-067
            enable_progress_bar=False,        # the _Progress lines replace the bar spam
            enable_model_summary=False,
            default_root_dir=tempfile.mkdtemp(prefix="exp3_effad_"),
        )
        self._engine.fit(model=self._model, datamodule=dm, ckpt_path=ckpt_path)
        self._fit_seconds = round(time.time() - t0, 1)
        return {
            "train_images": len(train_paths),
            "carrier_name": "efficientad",
            "anomalib_version": self._anomalib_version,
            "model_size": "small (anomalib default)",
            "fit_seconds": self._fit_seconds,
            "max_steps": self.cfg.max_steps,
            "num_workers": self.cfg.num_workers,
            "resumed_from_checkpoint": resumed,
            "recipe": ("anomalib default model/optimiser/augmentation; training "
                       "length set to the paper's 70,000 iterations (D-067)"),
        }

    # ---------------------------------------------------------------- score
    @torch.no_grad()
    def score(self, paths, out_hw):
        """Model's own pre_processor (resize to its 256 recipe + its transforms), raw
        forward -> InferenceBatch.anomaly_map, bilinear upsample to the eval size,
        then the study's shared Gaussian smoothing. Verified against anomalib 2.6.0:
        pre_processor(any-size 0-1 tensor) -> (1,3,256,256); forward -> InferenceBatch
        with anomaly_map (1,1,256,256)."""
        eh, ew = out_hw
        model = self._model.to(self.cfg.device).eval()
        pp = model.pre_processor
        for p in paths:
            im = Image.open(p).convert("RGB")
            x = torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).float()[None] / 255.0
            xb = pp(x).to(self.cfg.device)
            out = model(xb)
            amap = out.anomaly_map
            if amap.ndim == 3:
                amap = amap.unsqueeze(1)
            amap = F.interpolate(amap.float(), size=(eh, ew), mode="bilinear",
                                 align_corners=False)[0, 0]
            if self.cfg.smooth_sigma > 0:
                from carrier import _smooth
                amap = _smooth(amap[None, None], self.cfg.smooth_sigma)[0, 0]
            yield amap.cpu().numpy().astype(np.float32)

    def auto_batch(self) -> int:
        return 1
