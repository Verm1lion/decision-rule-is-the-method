"""Decompose the per-scene image perturbation caused by each illumination condition.

For scene s under condition c, let d = I_c - I_regular (grey levels, same scene, same
pixels). Split it into a global constant and a residual:

    d = m + r,   m = mean(d),   E[r] = 0

Three quantities, each with an explicit meaning, because "X% of the damage is a global
shift" is ambiguous otherwise:

  mean|d|            total perturbation, mean absolute
  mean|r|            perturbation left after subtracting the single best constant
  m^2 / E[d^2]       fraction of perturbation ENERGY carried by the constant
                     (exact decomposition: E[d^2] = m^2 + Var(d))
  1 - mean|r|/mean|d|  fraction of MEAN-ABSOLUTE perturbation removed by the constant

The two fractions differ a lot when the residual is heavy-tailed, which is why the number
must be quoted with its definition attached.

    python scripts/decompose_shift.py --object vial
"""

from __future__ import annotations

import argparse
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
NAME_RE = re.compile(r"^(\d+)_(.+)$")


def load_by_condition(d: Path, size):
    out = defaultdict(dict)
    for p in sorted(d.glob("*.png")):
        m = NAME_RE.match(p.stem)
        if not m:
            continue
        im = Image.open(p)
        if size:
            im = im.resize(size, Image.BILINEAR)
        out[m.group(2)][m.group(1)] = np.asarray(im, dtype=np.float32)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--object", default="vial")
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--size", type=int, nargs=2, default=None,
                    help="W H to resize to; default native")
    args = ap.parse_args()

    size = tuple(args.size) if args.size else None
    root = args.data / args.object / "test_public"
    per = defaultdict(dict)
    for sub in ("good", "bad"):
        for cond, scenes in load_by_condition(root / sub, size).items():
            for idx, arr in scenes.items():
                per[cond][f"{sub}/{idx}"] = arr

    if "regular" not in per:
        raise SystemExit("no `regular` condition found")
    base = per["regular"]

    print(f"object={args.object}  scenes={len(base)}  "
          f"resolution={'native' if not size else size}\n")
    hdr = ("condition", "mean|d|", "mean shift m", "mean|r|", "energy by m", "MAD removed")
    print("%-14s %9s %13s %9s %12s %12s" % hdr)

    rows = []
    for cond in sorted(per):
        if cond == "regular":
            continue
        tot_ad, tot_m, tot_ar, tot_e_m, tot_e_d = [], [], [], [], []
        for k, cur in per[cond].items():
            if k not in base:
                continue
            d = cur - base[k]
            m = float(d.mean())
            r = d - m
            tot_ad.append(float(np.abs(d).mean()))
            tot_m.append(m)
            tot_ar.append(float(np.abs(r).mean()))
            tot_e_m.append(m * m)
            tot_e_d.append(float((d * d).mean()))
        ad, mm, ar = np.mean(tot_ad), np.mean(tot_m), np.mean(tot_ar)
        energy = np.sum(tot_e_m) / np.sum(tot_e_d) * 100
        mad_removed = (1 - ar / ad) * 100
        rows.append((cond, ad, mm, ar, energy, mad_removed))
        print("%-14s %9.2f %+13.2f %9.2f %11.1f%% %11.1f%%"
              % (cond, ad, mm, ar, energy, mad_removed))

    print("\nReading:")
    print("  'energy by m'  = m^2 / E[d^2]: share of squared perturbation that is the constant.")
    print("  'MAD removed'  = 1 - mean|r|/mean|d|: share of mean-absolute perturbation the")
    print("                   constant accounts for.")
    print("\nThese two answer different questions and can differ by tens of points. Any claim")
    print("of the form 'X% of the damage is a global shift' must name which one it means --")
    print("and neither is the same thing as the share of the *metric* damage a per-image")
    print("normalisation recovers, which only the B0-B3 shoot-out can measure.")


if __name__ == "__main__":
    main()
