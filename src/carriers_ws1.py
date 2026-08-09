"""WS-1 carriers: PaDiM and PatchCore-WRN50.

These exist to answer one question the reviewer will ask first: are K2, K3 and K4 properties
of the decision layer, or of our particular detector? Answering it needs carriers that differ
in MECHANISM, not just in backbone -- which is why the auditor's original T2/T3 pair was
revised (D-053):

  * T2 = PaDiM              per-position multivariate Gaussian; Mahalanobis distance.
                            A DENSITY model. Genuinely different scoring mechanism from a
                            nearest-neighbour memory bank, and training-free.
  * T3 = PatchCore-WRN50    memory bank over WideResNet-50 features. Same family as our own
                            carrier but a CNN backbone -- included because it is the field's
                            default, not because it is mechanistically distant.

EfficientAD is deliberately NOT here. It applies its own validation-quantile map
normalisation as an integral component (0.9 and 0.995 quantiles, refs/pdf/2303.14535.pdf),
which is exactly our B3 rule -- so its output is already normalised and testing our decision
rules on top of it confounds K4. It runs at 256^2 only, as a harness anchor (D-053).

Both classes expose the same `fit(paths) -> dict` and `score(paths, out_hw) -> np.ndarray`
interface as src/carrier.py, so experiments/run_shootout.py drives them unchanged and every
metric, bootstrap and coverage table is computed by the same code that produced the existing
results. No new metric code is written for WS-1; only the score-map producer changes.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from carrier import _smooth  # one gaussian implementation, shared


# --------------------------------------------------------------------------- shared
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def _load_batch(paths, hw, device):
    h, w = hw
    xs = []
    for p in paths:
        im = Image.open(p).convert("RGB").resize((w, h), Image.BILINEAR)
        xs.append(torch.from_numpy(np.asarray(im)).permute(2, 0, 1).float() / 255.0)
    x = torch.stack(xs)
    return ((x - IMAGENET_MEAN) / IMAGENET_STD).to(device)


class _WRN50Features(torch.nn.Module):
    """WideResNet-50-2 layer2+layer3 features, concatenated at layer2's resolution.

    This is the PatchCore recipe: mid-level layers, because layer1 is too generic and layer4
    too task-specific and too coarse. 512 + 1024 = 1536 dimensions per position.
    """

    def __init__(self, device):
        super().__init__()
        from torchvision.models import Wide_ResNet50_2_Weights, wide_resnet50_2
        m = wide_resnet50_2(weights=Wide_ResNet50_2_Weights.IMAGENET1K_V1)
        m.eval().to(device)
        for p in m.parameters():
            p.requires_grad_(False)
        self.stem = torch.nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool, m.layer1)
        self.layer2, self.layer3 = m.layer2, m.layer3
        self.dim = 512 + 1024

    @torch.no_grad()
    def forward(self, x):
        f1 = self.layer2(self.stem(x))
        f2 = self.layer3(f1)
        f2 = F.interpolate(f2, size=f1.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat([f1, f2], dim=1)          # (B, 1536, H/8, W/8)


@dataclass
class WS1Config:
    height: int = 256
    width: int = 256
    smooth_sigma: float = 4.0
    seed: int = 42
    batch: int = 8
    device: str = field(default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu")
    # PaDiM only: random projection of the feature dimension. PaDiM stores a d x d covariance
    # PER POSITION, so memory is n_positions * d^2 -- the term that decides whether native
    # resolution fits at all. The original paper uses 100 of 1792 dims; we keep 100.
    padim_dims: int = 100

    def __post_init__(self):
        """Scale the batch to the input size.

        MEASURED failure: batch=8 at 2048x2448 asks for a 3.85 GB feature tensor in
        _WRN50Features.forward (8 x 256x306 x 1536 x 4B) and OOMs a 15 GB card before PaDiM's
        covariance is even allocated. The cost is linear in batch x pixels, so hold that
        product roughly constant instead of the batch count.

        6 MP per batch keeps every level we run inside ~0.6 GB of feature tensor: batch 8 at
        256^2 and L1, batch 8 at L2 (0.66 MP x 8 = 5.3 MP, which ran fine), batch 1 at native.
        """
        budget_px = 6_000_000
        self.batch = max(1, min(8, budget_px // max(self.height * self.width, 1)))


# --------------------------------------------------------------------------- T3
class PatchCoreWRN50:
    """Memory bank over WideResNet-50 features, k-NN scored. Training-free."""

    MAX_BANK = 150_000        # 150k x 1536 x 4B = 0.92 GB on the GPU

    def __init__(self, cfg: WS1Config, bank_fraction: float = 0.10):
        self.cfg = cfg
        self.bank_fraction = bank_fraction
        self.net = _WRN50Features(cfg.device)
        self.bank: torch.Tensor | None = None
        self.grid: tuple[int, int] | None = None

    @torch.no_grad()
    def _feats(self, paths):
        out = []
        for i in range(0, len(paths), self.cfg.batch):
            x = _load_batch(paths[i:i + self.cfg.batch],
                            (self.cfg.height, self.cfg.width), self.cfg.device)
            f = self.net(x)
            b, d, gh, gw = f.shape
            self.grid = (gh, gw)
            out.append(F.normalize(f.permute(0, 2, 3, 1).reshape(b, gh * gw, d), dim=-1).cpu())
        return torch.cat(out)

    def auto_batch(self) -> int:
        return self.cfg.batch

    def fit(self, train_paths, batch_size=None) -> dict:
        """Coreset while streaming, never after.

        MEASURED failure: stacking the full training feature tensor and subsampling it
        afterwards needs n_train x n_positions x 1536 x 4 bytes -- 74 GB on vial at native,
        141 GB on wallplugs. The process was SIGKILLed by the host OOM killer (rc=-9), and no
        GPU would have helped, because the tensor never reaches the GPU.

        The bank is also capped in absolute size rather than as a fraction of the input. A
        fraction of a native-resolution training set is enormous at 1536 dimensions, and
        PatchCore's own recipe targets a coreset SIZE. MAX_BANK vectors is 0.92 GB, which
        fits a T4 alongside the model.
        """
        t0 = time.time()
        paths = list(train_paths)
        g = torch.Generator().manual_seed(self.cfg.seed)
        chunks, kept, seen, p, d = [], 0, 0, None, None
        for i in range(0, len(paths), self.cfg.batch):
            f = self._feats(paths[i:i + self.cfg.batch])       # (b, P, d) cpu
            b, p, d = f.shape
            if seen == 0:
                total = len(paths) * p
                target = min(self.MAX_BANK, max(1, int(total * self.bank_fraction)))
            flat = f.reshape(-1, d)
            # Take this batch's proportional share, so the coreset stays uniform over the
            # whole training set rather than over whichever images happened to come first.
            share = max(1, round(target * flat.shape[0] / total))
            idx = torch.randperm(flat.shape[0], generator=g)[:share]
            chunks.append(flat[idx].clone())
            kept += idx.numel()
            seen += b
            del f, flat
        bank = torch.cat(chunks)[:target]
        del chunks
        self.bank = bank.to(self.cfg.device)
        return {"carrier": "patchcore_wrn50", "train_images": seen, "patches_per_image": p,
                "dim": d, "bank_size": int(self.bank.shape[0]),
                "bank_mb": round(self.bank.numel() * self.bank.element_size() / 1e6, 1),
                "bank_fraction": self.bank_fraction, "bank_cap": self.MAX_BANK,
                "batch": self.cfg.batch,
                "fit_seconds": round(time.time() - t0, 1)}

    @torch.no_grad()
    def score(self, paths, out_hw, batch_size=None, chunk=None) -> np.ndarray:
        if self.bank is None:
            raise RuntimeError("call fit() first")
        maps = []
        for i in range(0, len(paths), self.cfg.batch):
            f = self._feats(list(paths)[i:i + self.cfg.batch]).to(self.cfg.device)
            b, p, d = f.shape
            flat = f.reshape(-1, d)
            best = torch.full((flat.shape[0],), float("inf"), device=self.cfg.device)
            ch = chunk or max(1024, min(8192, 2 ** 26 // max(p, 1)))
            for s in range(0, self.bank.shape[0], ch):
                sim = flat @ self.bank[s:s + ch].T
                best = torch.minimum(best, 1.0 - sim.max(dim=1).values.float())
            gh, gw = self.grid
            up = F.interpolate(best.reshape(b, 1, gh, gw), size=out_hw,
                               mode="bilinear", align_corners=False)
            maps.append(_smooth(up, self.cfg.smooth_sigma).squeeze(1).cpu().numpy())
        return np.concatenate(maps).astype(np.float32)


# --------------------------------------------------------------------------- T2
class PaDiM:
    """Per-position multivariate Gaussian; score is the Mahalanobis distance.

    Memory is the whole story at native resolution: one d x d covariance per grid position,
    so n_positions * d^2 * 4 bytes. At d=100 and a 256x256 input (32x32 grid) that is 41 MB;
    at a 2448x2048 input (306x256 grid) it is 3.1 GB, and the inverse doubles it. That is the
    number the smoke run measures, and the reason A100 memory is the only thing WS-1 needs
    beyond a laptop GPU.
    """

    def __init__(self, cfg: WS1Config):
        self.cfg = cfg
        self.net = _WRN50Features(cfg.device)
        self.mean: torch.Tensor | None = None       # (P, d)
        self.inv_cov: torch.Tensor | None = None    # (P, d, d)
        self.proj: torch.Tensor | None = None       # (D, d)
        self.grid: tuple[int, int] | None = None

    @torch.no_grad()
    def _feats(self, paths):
        out = []
        for i in range(0, len(paths), self.cfg.batch):
            x = _load_batch(paths[i:i + self.cfg.batch],
                            (self.cfg.height, self.cfg.width), self.cfg.device)
            f = self.net(x)
            b, d, gh, gw = f.shape
            self.grid = (gh, gw)
            f = f.permute(0, 2, 3, 1).reshape(b, gh * gw, d)
            if self.proj is None:
                g = torch.Generator(device="cpu").manual_seed(self.cfg.seed)
                idx = torch.randperm(d, generator=g)[:self.cfg.padim_dims]
                self.proj = idx.to(self.cfg.device)
            out.append(f[:, :, self.proj].cpu())
        return torch.cat(out)                        # (N, P, d)

    def memory_estimate_gb(self) -> float:
        gh, gw = self.grid
        d = self.cfg.padim_dims
        return gh * gw * d * d * 4 * 2 / 1e9         # covariance + its inverse, float32

    def auto_batch(self) -> int:
        return self.cfg.batch

    def fit(self, train_paths, batch_size=None) -> dict:
        """Streaming covariance: never hold the whole training feature stack.

        The obvious implementation stacks all (N, P, d) features and calls einsum. At
        wallplugs native that is 293 x 78,336 x 100 x 4 = 9.2 GB of host RAM *before* the
        3.1 GB covariance, which exceeds a standard Colab instance. Accumulating first and
        second moments batch by batch costs the same arithmetic and holds only the
        accumulators, so peak RAM is set by the covariance alone -- which we cannot avoid,
        since it IS the model.

        Accumulators are float64: the one-pass identity cov = (S2 - N*mu*mu^T)/(N-1)
        subtracts two large similar numbers, and float32 loses several digits doing it.
        """
        t0 = time.time()
        paths = list(train_paths)

        # Pass 1: the mean. Cheap, and it lets pass 2 accumulate CENTRED products, which is
        # numerically stable in float32 -- so the covariance never has to exist in float64.
        # At wallplugs native a float64 covariance is 6.3 GB and torch.linalg.inv allocates
        # another, which is 12.5 GB of host RAM for one matrix inverse.
        s1, n = None, 0
        for i in range(0, len(paths), self.cfg.batch):
            f = self._feats(paths[i:i + self.cfg.batch])
            s1 = f.sum(dim=0) if s1 is None else s1 + f.sum(dim=0)
            n += f.shape[0]
            del f
        mean = s1 / n
        del s1

        # Pass 2: centred second moment, in place.
        cov = None
        for i in range(0, len(paths), self.cfg.batch):
            f = self._feats(paths[i:i + self.cfg.batch]) - mean.unsqueeze(0)
            c = torch.einsum("bpi,bpj->pij", f, f)
            cov = c if cov is None else cov + c
            del f, c
        cov /= max(n - 1, 1)
        cov += 0.01 * torch.eye(cov.shape[-1]).unsqueeze(0)

        # Invert in position chunks, writing into a preallocated output, so peak memory is
        # one covariance plus one chunk rather than two full covariances.
        inv = torch.empty_like(cov)
        step = max(1, 4096)
        for s in range(0, cov.shape[0], step):
            inv[s:s + step] = torch.linalg.inv(cov[s:s + step])
        del cov
        self.mean = mean.to(self.cfg.device)
        self.inv_cov = inv.to(self.cfg.device)
        del inv
        return {"carrier": "padim", "train_images": n, "patches_per_image": self.mean.shape[0],
                "dim": self.mean.shape[1], "batch": self.cfg.batch, "passes": 2,
                "cov_gb": round(self.memory_estimate_gb(), 3),
                "fit_seconds": round(time.time() - t0, 1)}

    @torch.no_grad()
    def score(self, paths, out_hw, batch_size=None, chunk=None) -> np.ndarray:
        if self.inv_cov is None:
            raise RuntimeError("call fit() first")
        maps = []
        for i in range(0, len(paths), self.cfg.batch):
            f = self._feats(list(paths)[i:i + self.cfg.batch]).to(self.cfg.device)
            xc = f - self.mean.unsqueeze(0)                       # (B, P, d)
            m = torch.einsum("bpi,pij,bpj->bp", xc, self.inv_cov, xc).clamp_min(0).sqrt()
            gh, gw = self.grid
            up = F.interpolate(m.reshape(-1, 1, gh, gw), size=out_hw,
                               mode="bilinear", align_corners=False)
            maps.append(_smooth(up, self.cfg.smooth_sigma).squeeze(1).cpu().numpy())
        return np.concatenate(maps).astype(np.float32)


CARRIERS = {"padim": PaDiM, "patchcore_wrn50": PatchCoreWRN50}
