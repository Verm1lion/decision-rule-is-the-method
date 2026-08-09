"""Does any rule land inside a tolerance band around its nominal rate? Per object, per rule.

The auditor ran D-052's proposed K3 criterion against our own native data before approving
it -- on the principle that a replication criterion's first test is whether the original
carrier passes it. It does not, on 3 of 7 objects. This script is our independent check of
that, and of the sharper thing it exposed: the manuscript's highlight says "No rule attains
its nominal false-positive rate", and the table does not support that.

Band [0.90, 1.10] around achieved/nominal, at q = 0.1%, per D-052.

    python scripts/k3_inband.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import utf8_stdout  # noqa: F401,E402

ROOT = Path(__file__).resolve().parent.parent
IN_SCOPE = ["vial", "fabric", "sheet_metal", "walnuts", "rice", "fruit_jelly", "wallplugs"]
RULES = ["B0_raw", "B1_per_image_z", "B2_quantile_map", "C2_robust_conformal"]
LO, HI = 0.90, 1.10
Q = "0.001"


def main():
    per = {}
    for obj in IN_SCOPE:
        d = json.loads((ROOT / "results" / f"shootout_{obj}_L3.json").read_text())
        conds = d["conditions"]
        per[obj] = {}
        for rn in RULES:
            cov = d["rules"].get(rn, {}).get("coverage", {}).get(Q)
            if not cov:
                continue
            ratios = [cov[c]["ratio_to_nominal"] for c in conds]
            inband = [r for r in ratios if LO <= r <= HI]
            per[obj][rn] = {"n_conditions": len(ratios),
                            "n_in_band": len(inband),
                            "frac_in_band": len(inband) / len(ratios),
                            "min": min(ratios), "max": max(ratios)}

    hdr = f"{'object':13s} " + " ".join(f"{r.split('_')[0]:>12}" for r in RULES)
    print(f"fraction of conditions with achieved/nominal in [{LO}, {HI}] at q=0.1%\n")
    print(hdr)
    print("-" * len(hdr))
    for obj in IN_SCOPE:
        cells = []
        for rn in RULES:
            v = per[obj].get(rn)
            cells.append("          --" if not v
                         else f"{v['n_in_band']}/{v['n_conditions']}={v['frac_in_band']:.2f}"
                              .rjust(12))
        print(f"{obj:13s} " + " ".join(cells))

    print()
    # The proposed criterion: frac_in_band <= 1/3 for EVERY rule.
    fails = [o for o in IN_SCOPE
             if any(v["frac_in_band"] > 1 / 3 for v in per[o].values())]
    print(f"D-052 criterion (every rule <= 1/3 in band): FAILS on {len(fails)}/7 -> {fails}")

    # The auditor's proposal: gate on B0 alone.
    b0 = {o: per[o]["B0_raw"]["frac_in_band"] for o in IN_SCOPE}
    b0_fail = [o for o, f in b0.items() if f > 1 / 7]
    print(f"B0-only gate (<= 1/7 in band): FAILS on {len(b0_fail)}/7 -> {b0_fail}")
    never = [o for o, f in b0.items() if f == 0.0]
    print(f"objects where B0 reaches nominal on NO condition: {len(never)}/7 -> {never}")

    # And the spread the auditor wants reported instead of a 'no rule' claim.
    allf = [v["frac_in_band"] for o in IN_SCOPE for v in per[o].values()]
    print(f"\nin-band fraction across all (object, rule) pairs: "
          f"{min(allf):.2f} to {max(allf):.2f}  (n={len(allf)})")

    dest = ROOT / "results" / "k3_inband.json"
    dest.write_text(json.dumps({
        "band": [LO, HI], "q": Q,
        "note": ("Checks whether any rule attains its nominal false-positive rate. The "
                 "manuscript's 'no rule attains it' phrasing is not supported; B0 -- the "
                 "benchmark's own baseline -- is the claim that survives."),
        "per_object": per,
        "b0_frac_in_band": b0,
        "b0_never_reaches_nominal": never,
        "d052_criterion_failures": fails,
    }, indent=2))
    print(f"wrote {dest.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
