"""Is `test_private_mixed` the same set of scenes as `test_private`, in any order?

D-023 showed that index k in one split is not scene k in the other. That rules out an
*aligned* pairing but not a *permuted* one: the paper says the mixed split re-shoots the same
scenes, which could be true with the files in a different order.

So for every private image, take the maximum NCC over ALL mixed images (n^2 comparisons,
seconds at low resolution) and look at where that maximum sits:

  * clustered near the same-scene level  -> the set is the same, only permuted; D-011 survives
    in permuted form and a matching can be recovered
  * sitting at the different-scene level -> the scenes genuinely differ; D-023 is final

The two levels are calibrated on `test_public`, where the pairing is certain: same scene
under a different light gives NCC ~0.995, different scenes ~0.87.

    python scripts/test_private_pairing.py --object vial
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent


def stack(paths, size):
    out = np.empty((len(paths), size * size), dtype=np.float32)
    for i, p in enumerate(paths):
        a = np.asarray(Image.open(p).convert("L").resize((size, size), Image.BILINEAR),
                       dtype=np.float32).ravel()
        a -= a.mean()
        s = a.std()
        out[i] = a / (s if s > 1e-9 else 1.0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--object", default="vial")
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--size", type=int, default=128)
    args = ap.parse_args()

    root = args.data / args.object
    priv = sorted((root / "test_private").glob("*.png"))
    mixed = sorted((root / "test_private_mixed").glob("*.png"))
    print(f"{args.object}: {len(priv)} private vs {len(mixed)} mixed, "
          f"{args.size}x{args.size} grayscale, {len(priv)*len(mixed):,} comparisons")

    A = stack(priv, args.size)
    B = stack(mixed, args.size)
    ncc = (A @ B.T) / A.shape[1]                       # (n_priv, n_mixed)

    best = ncc.max(axis=1)
    arg = ncc.argmax(axis=1)
    diag = np.diag(ncc) if ncc.shape[0] == ncc.shape[1] else None

    print(f"\nmax-NCC over all mixed images, per private image:")
    for q in (0, 5, 25, 50, 75, 95, 100):
        print(f"   p{q:<3d} {np.percentile(best, q):+.4f}")
    print(f"   mean {best.mean():+.4f}")

    if diag is not None:
        print(f"\nsame-index NCC (the D-023 test): mean {diag.mean():+.4f}")
        print(f"argmax == index          : {int((arg == np.arange(len(arg))).sum())} "
              f"/ {len(arg)}")

    # Is the best match one-to-one? A genuine permutation is a bijection.
    uniq = len(set(arg.tolist()))
    print(f"distinct argmax targets  : {uniq} / {len(arg)}  "
          f"({'bijective-ish' if uniq > 0.9 * len(arg) else 'many-to-one -> not a permutation'})")

    # Calibration from test_public, where pairing is certain.
    pub = root / "test_public"
    reg = sorted((pub / "bad").glob("*_regular.png"))
    und = sorted((pub / "bad").glob("*_underexposed.png"))
    if reg and und:
        P, Q = stack(reg, args.size), stack(und, args.size)
        m = (P @ Q.T) / P.shape[1]
        same = np.diag(m)
        off = m[~np.eye(len(m), dtype=bool)]
        print(f"\ncalibration on test_public (pairing certain):")
        print(f"   same scene      mean {same.mean():+.4f}  min {same.min():+.4f}")
        print(f"   different scene mean {off.mean():+.4f}  max {off.max():+.4f}")
        print(f"   max-NCC if the set matched would land near {same.mean():+.4f}")

        # The decisive comparison is against the BEST achievable non-match, not against the
        # worst true match: a partner scoring above every different-scene pair cannot be a
        # coincidence. Using same.min() as the bar is far too strict and mislabels a clear
        # match as ambiguous.
        ceiling_non_match = float(off.max())
        n_above = int((best > ceiling_non_match).sum())
        frac = n_above / len(best)
        print(f"\nverdict: best non-match on test_public scores {ceiling_non_match:+.4f}. "
              f"{n_above}/{len(best)} ({frac:.0%}) private images have a mixed partner "
              f"scoring ABOVE that.")
        if frac > 0.9:
            print("  -> THE SET IS THE SAME, only the ORDER differs. D-011 survives in")
            print("     permuted form; D-023's strong claim is withdrawn. An aligned")
            print("     pairing does not exist, but a recoverable one does.")
        elif frac < 0.1:
            print("  -> no partner for almost any image: the splits really do differ.")
        else:
            print("  -> ambiguous; needs a stronger descriptor than grayscale NCC.")


if __name__ == "__main__":
    main()
