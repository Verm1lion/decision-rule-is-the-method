"""Carrier detector: frozen DINOv2 + patch memory bank.

Deliberately NOT a contribution. This is the vehicle that produces anomaly maps so that the
calibration work has something to calibrate. It is a plain PatchCore-style nearest-neighbour
detector over frozen DINOv2 patch tokens: no training, no fine-tuning, one GPU.

The only thing that matters here is that it is *competent and fixed*. Every calibration
result is reported with AucPro alongside (D-016) precisely so that a change in SegF1 can be
attributed to the decision rule rather than to this file.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


@dataclass
class CarrierConfig:
    backbone: str = "dinov2_vits14"      # 384-dim, ~21M params; fits 8 GB comfortably
    # Input is resized to these dims (both divisible by 14). vial is 1400x1900 portrait,
    # so keep the aspect ratio roughly: 448/616 = 0.727 vs 1400/1900 = 0.737.
    width: int = 448
    height: int = 616
    layer: int = -1                       # which transformer block's tokens to use
    bank_fraction: float = 0.25           # random coreset over train patches
    neighbours: int = 1                   # k in the k-NN score
    smooth_sigma: float = 4.0             # gaussian blur on the upsampled map, in px
    seed: int = 42
    device: str = field(default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu")

    @property
    def grid(self) -> tuple[int, int]:
        return self.height // 14, self.width // 14


def _gaussian_kernel1d(sigma: float, device) -> torch.Tensor:
    radius = max(1, int(3 * sigma))
    x = torch.arange(-radius, radius + 1, dtype=torch.float32, device=device)
    k = torch.exp(-(x**2) / (2 * sigma**2))
    return k / k.sum()


def _smooth(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable gaussian blur on an (N,1,H,W) tensor."""
    if sigma <= 0:
        return x
    k = _gaussian_kernel1d(sigma, x.device)
    r = (k.numel() - 1) // 2
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1))
    x = F.conv2d(F.pad(x, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1))
    return x


class Carrier:
    def __init__(self, cfg: CarrierConfig):
        self.cfg = cfg
        torch.manual_seed(cfg.seed)
        self.model = torch.hub.load("facebookresearch/dinov2", cfg.backbone, verbose=False)
        self.model.eval().to(cfg.device)
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.bank: torch.Tensor | None = None

    # ------------------------------------------------------------------ features
    def _load(self, path: Path) -> torch.Tensor:
        im = Image.open(path).convert("RGB").resize(
            (self.cfg.width, self.cfg.height), Image.BILINEAR
        )
        a = torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0)
        a = a.permute(2, 0, 1)
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        return (a - mean) / std

    @torch.no_grad()
    def features(self, paths: list[Path], batch_size: int = 8) -> torch.Tensor:
        """-> (n_images, n_patches, dim), L2-normalised, float16 on the compute device."""
        out = []
        for i in range(0, len(paths), batch_size):
            batch = torch.stack([self._load(p) for p in paths[i : i + batch_size]])
            batch = batch.to(self.cfg.device)
            with torch.autocast(self.cfg.device, dtype=torch.float16,
                                enabled=self.cfg.device == "cuda"):
                res = self.model.get_intermediate_layers(batch, n=1, reshape=False)[0]
            out.append(F.normalize(res.float(), dim=-1).half().cpu())
        return torch.cat(out)

    # ------------------------------------------------------------------ fit / score
    def auto_batch(self) -> int:
        """Pick a batch size from the token count so large inputs do not OOM on 8 GB.

        Attention cost grows with the square of the token count, so the batch has to shrink
        as the input grows. These bounds were measured on an RTX 4060 Laptop (8 GB), not
        guessed; the run prints peak memory so they can be re-checked.
        """
        p = (self.cfg.height // 14) * (self.cfg.width // 14)
        if p <= 2000:
            return 8
        if p <= 6000:
            return 4
        if p <= 10000:
            return 2
        return 1

    def fit(self, train_paths: list[Path], batch_size: int | None = None) -> dict:
        t0 = time.time()
        feats = self.features(train_paths, batch_size or self.auto_batch())   # (N, P, D)
        n, p, d = feats.shape
        flat = feats.reshape(-1, d)
        g = torch.Generator().manual_seed(self.cfg.seed)
        keep = int(flat.shape[0] * self.cfg.bank_fraction)
        idx = torch.randperm(flat.shape[0], generator=g)[:keep]
        self.bank = flat[idx].to(self.cfg.device)
        return {
            "train_images": n,
            "patches_per_image": p,
            "dim": d,
            "bank_size": int(self.bank.shape[0]),
            "bank_mb": round(self.bank.numel() * self.bank.element_size() / 1e6, 1),
            "fit_seconds": round(time.time() - t0, 1),
        }

    @torch.no_grad()
    def score(self, paths: list[Path], out_hw: tuple[int, int], batch_size: int | None = None,
              chunk: int | None = None) -> np.ndarray:
        """-> (n_images, H, W) float32 anomaly maps at `out_hw`.

        Score of a patch is its distance to the nearest bank entry. Features are
        L2-normalised so the cosine distance is 1 - dot, in [0, 2].
        """
        if self.bank is None:
            raise RuntimeError("call fit() first")
        batch_size = batch_size or self.auto_batch()
        # The distance matrix is (batch*patches) x chunk; cap its element count so the
        # chunk shrinks automatically as the input resolution grows.
        if chunk is None:
            per_batch = batch_size * (self.cfg.height // 14) * (self.cfg.width // 14)
            chunk = int(max(1024, min(8192, 2 ** 27 // max(per_batch, 1))))
        gh, gw = self.cfg.grid
        maps = []
        for i in range(0, len(paths), batch_size):
            f = self.features(paths[i : i + batch_size], batch_size).to(self.cfg.device)
            b, p, d = f.shape
            flat = f.reshape(-1, d)
            best = torch.full((flat.shape[0],), float("inf"), device=self.cfg.device)
            for s in range(0, self.bank.shape[0], chunk):
                sim = flat @ self.bank[s : s + chunk].T          # (BP, chunk)
                if self.cfg.neighbours == 1:
                    m = sim.max(dim=1).values
                else:
                    m = sim.topk(min(self.cfg.neighbours, sim.shape[1]), dim=1).values.mean(1)
                best = torch.minimum(best, 1.0 - m.float())
            grid = best.reshape(b, 1, gh, gw)
            up = F.interpolate(grid, size=out_hw, mode="bilinear", align_corners=False)
            maps.append(_smooth(up, self.cfg.smooth_sigma).squeeze(1).cpu().numpy())
        return np.concatenate(maps).astype(np.float32)
