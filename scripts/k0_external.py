"""K0 on the external carriers: derive the rule-induced SegF1 spread from WS-1 artefacts.

Q1-GATE Faz 6c / S2-A (closes reviewer objections R1.2/R1.5 in part): K0's headline --
the decision rule alone moves SegF1 -- was measured only on our own carrier. The WS-1
replication runs (PaDiM, PatchCore-WRN50 x vial, sheet_metal, wallplugs at native) already
recorded per-rule SegF1 rows; this script DERIVES the K0 quantity from those existing
artefacts. No new run, no new claim strength: the output states the rule-spread each
external carrier exhibits, on the same mixture axis as the paper's own K0
(0.5*regular + 0.5*mean over shifted conditions).

    python scripts/k0_external.py   -> results/k0_external.json
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "src"))
import utf8_stdout  # noqa: F401,E402
import json
from pathlib import Path

ROOT = _Path(__file__).resolve().parent.parent
CARS = ["padim", "patchcore_wrn50"]
OBJS = ["vial", "sheet_metal", "wallplugs"]
RULES = ["B0_raw", "B1_per_image_z", "B2_quantile_map", "C2_robust_conformal"]


def mixture_segf1(d: dict, rule: str) -> float:
    rows = d["rules"][rule]["rows"]
    reg = rows["regular"]["SegF1_micro"]
    shifted = [c for c in d["conditions"] if c != "regular"]
    mix = sum(rows[c]["SegF1_micro"] for c in shifted) / len(shifted)
    return 0.5 * reg + 0.5 * mix


def main():
    out = {"definition": ("mixture-axis SegF1 per rule = 0.5*regular + 0.5*mean(shifted), "
                          "identical to the paper's K0 axis; derived from the existing "
                          "WS-1 native artefacts, no new run"),
           "carriers": {}}
    for car in CARS:
        out["carriers"][car] = {}
        for obj in OBJS:
            p = ROOT / "results" / "ws1" / f"shootout_{obj}_native_{car}.json"
            d = json.loads(p.read_text(encoding="utf-8"))
            vals = {r: mixture_segf1(d, r) for r in RULES}
            best = max(vals, key=vals.get)
            worst = min(vals, key=vals.get)
            zero = vals[worst] <= 1e-9
            spread = None if zero else round(vals[best] / vals[worst], 4)
            out["carriers"][car][obj] = {
                "segf1_mixture_by_rule": {k: round(v, 6) for k, v in vals.items()},
                "best_rule": best, "worst_rule": worst,
                # a zero worst rule means the ratio is undefined: the rule choice
                # annihilates segmentation entirely -- reported as the flag, not as inf
                "worst_is_zero": zero,
                "spread_best_over_worst": spread,
            }
            print(f"{car:16s} {obj:12s} "
                  f"spread {'ZERO-WORST' if zero else f'{spread:6.2f}x'}  "
                  f"best {best.split('_')[0]} {vals[best]:.4f}  "
                  f"worst {worst.split('_')[0]} {vals[worst]:.4f}")
    finite = [out["carriers"][c][o]["spread_best_over_worst"] for c in CARS for o in OBJS
              if out["carriers"][c][o]["spread_best_over_worst"] is not None]
    out["spread_range_finite"] = [min(finite), max(finite)]
    out["zero_worst_pairs"] = [f"{c}/{o}" for c in CARS for o in OBJS
                               if out["carriers"][c][o]["worst_is_zero"]]
    dest = ROOT / "results" / "k0_external.json"
    dest.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"finite spread {out['spread_range_finite'][0]:.2f}x-"
          f"{out['spread_range_finite'][1]:.2f}x, zero-worst: "
          f"{out['zero_worst_pairs']} -> {dest.name}")


if __name__ == "__main__":
    main()
