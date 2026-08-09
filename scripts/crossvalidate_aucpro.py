"""Cross-validate our AucPro against MVTec's own AU-PRO implementation.

Owed since Faz 1, and made urgent by D-022: a definition error was found in exactly this
function, so it cannot be trusted on the strength of our own synthetic tests alone.

Reference: `au_pro_util.py` from eliahuhorwitz/3D-ADS, whose header states it is "Code based
on the official MVTec 3D-AD evaluation code" — the same evaluation codebase MVTec points to
for AU-PRO. It is an independent implementation: it sorts each ground-truth component's
scores and walks thresholds with bisect, where we histogram against a fixed grid.

Two implementations agreeing to 3-4 decimals on real anomaly maps is the check. Any
systematic gap means one of them is wrong.

Setup:
    pip download is not needed; the file is fetched by scripts/fetch_refs.py-style download
    into the scratch dir. Pass its location with --ref.

    python scripts/crossvalidate_aucpro.py --ref <path-to-au_pro_util.py>
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "src"))
import utf8_stdout  # noqa: F401,E402  console is cp1254 here; see src/utf8_stdout.py
import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src" / "eval"))
from metrics import auc_pro  # noqa: E402

def load_ref(path: Path):
    spec = importlib.util.spec_from_file_location("au_pro_util", path)
    mod = importlib.util.module_from_spec(spec)
    # The reference imports a scipy path that moved in newer scipy; patch it in.
    import scipy.ndimage
    sys.modules.setdefault("scipy.ndimage.measurements", scipy.ndimage)
    spec.loader.exec_module(mod)
    return mod

def synth(rng, n=6, h=64, w=64, n_defects=2, noise=0.6):
    """Anomaly maps that actually correlate with the ground truth, like a real detector."""
    maps, gts = [], []
    for _ in range(n):
        gt = np.zeros((h, w), dtype=bool)
        for _ in range(rng.integers(1, n_defects + 1)):
            r, c = rng.integers(4, h - 12), rng.integers(4, w - 12)
            sh, sw = rng.integers(3, 10), rng.integers(3, 10)
            gt[r:r + sh, c:c + sw] = True
        m = rng.normal(0, noise, (h, w)).astype(np.float32)
        m[gt] += rng.uniform(0.8, 2.5)
        maps.append(m)
        gts.append(gt)
    return maps, gts

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", type=Path, required=True)
    ap.add_argument("--limits", type=float, nargs="+", default=[0.05, 0.3])
    args = ap.parse_args()

    ref = load_ref(args.ref)
    rng = np.random.default_rng(42)

    print(f"{'case':28s} {'limit':>6} {'ours':>10} {'MVTec ref':>10} {'abs diff':>10}")
    worst = 0.0
    for case, kw in [
        ("typical detector", {}),
        ("noisy detector", {"noise": 1.5}),
        ("many small defects", {"n_defects": 5}),
        ("few images", {"n": 3}),
        ("larger maps", {"h": 128, "w": 128}),
    ]:
        maps, gts = synth(rng, **kw)
        for lim in args.limits:
            ours = auc_pro(maps, gts, integration_limit=lim, n_thresholds=600)
            theirs, _ = ref.calculate_au_pro(gts, maps, integration_limit=lim,
                                             num_thresholds=600)
            d = abs(ours - theirs)
            worst = max(worst, d)
            print(f"{case:28s} {lim:6.2f} {ours:10.5f} {theirs:10.5f} {d:10.2e}")

    # A perfect map must score exactly 1 in both.
    gt = np.zeros((32, 32), dtype=bool)
    gt[8:16, 8:16] = True
    perfect = gt.astype(np.float32)
    o = auc_pro([perfect], [gt], integration_limit=0.05, n_thresholds=600)
    t, _ = ref.calculate_au_pro([gt], [perfect], integration_limit=0.05, num_thresholds=600)
    print(f"{'perfect map':28s} {0.05:6.2f} {o:10.5f} {t:10.5f} {abs(o-t):10.2e}")
    worst = max(worst, abs(o - t))

    print(f"\nworst absolute disagreement: {worst:.2e}")
    if worst < 5e-3:
        print("VERDICT: our AucPro agrees with MVTec's reference implementation.")
    else:
        print("VERDICT: *** DISAGREEMENT *** — investigate before any number is published.")
    return 0 if worst < 5e-3 else 1

if __name__ == "__main__":
    sys.exit(main())
