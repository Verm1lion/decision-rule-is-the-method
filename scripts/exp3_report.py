"""EXP-03 verdicts: apply the FROZEN reading rules to the EfficientAD artefacts.

Transcribed from experiments/EXP-03.md (frozen 2026-08-05 before implementation):
  K1  descriptive -- count objects where ClassF1 == 2p/(1+p) exactly (vs reported value).
  K3  descriptive with WS-1's criterion at q=0.001: B0 in-band ([0.90,1.10]) fraction
      <= 1/7 -> "never reaches nominal" holds on this carrier too; else it feeds K3's
      carrier-specificity reading as a third data point. Both outcomes publishable.
  K4  the ONE pass/fail bar: B1 and C2 drift >= 2x B2's drift on >= 4/7 objects.
      Drift = max-min of achieved/nominal over conditions, averaged over the 4 q levels
      (the tab_ws1 statistic).
  K0  derived spread (mixture-axis SegF1 best/worst per object); no bar.

    python scripts/exp3_report.py [--dir results/exp3]
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "src"))
import utf8_stdout  # noqa: F401,E402
import argparse
import json
from pathlib import Path

ROOT = _Path(__file__).resolve().parent.parent
MVTEC = ["vial", "fabric", "sheet_metal", "walnuts", "rice", "fruit_jelly", "wallplugs"]
BAND = (0.90, 1.10)
QS = ("0.001", "0.005", "0.01", "0.05")


def drift(art, rule):
    tot = 0.0
    for q in QS:
        cov = art["rules"][rule]["coverage"][q]
        vals = [cov[c]["ratio_to_nominal"] for c in art["conditions"]]
        tot += max(vals) - min(vals)
    return tot / len(QS)


def mixture_segf1(art, rule):
    rows = art["rules"][rule]["rows"]
    reg = rows["regular"]["SegF1_micro"]
    sh = [c for c in art["conditions"] if c != "regular"]
    return 0.5 * reg + 0.5 * sum(rows[c]["SegF1_micro"] for c in sh) / len(sh)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=ROOT / "results" / "exp3")
    args = ap.parse_args()

    arts, failed = {}, []
    for o in MVTEC:
        p = args.dir / f"shootout_{o}_exp3_efficientad.json"
        if p.exists():
            arts[o] = json.loads(p.read_text(encoding="utf-8"))
        elif (args.dir / f"{o}_FAILED.txt").exists():
            failed.append(o)
    n = len(arts)
    if n == 0:
        print("hic artefakt yok"); return 1

    # K1
    k1_hits = []
    for o, a in arts.items():
        r = a["rules"]["B0_raw"]["rows"]["regular"]
        if abs(r["ClassF1"] - r["ClassF1_always_reject"]) < 1e-9:
            k1_hits.append(o)

    # K3 (q=0.001, B0, WS-1 criterion)
    k3 = {}
    for o, a in arts.items():
        cov = a["rules"]["B0_raw"]["coverage"]["0.001"]
        inb = sum(1 for c in a["conditions"]
                  if BAND[0] <= cov[c]["ratio_to_nominal"] <= BAND[1])
        k3[o] = {"in_band": inb, "n_conditions": len(a["conditions"]),
                 "le_1_of_7": inb / len(a["conditions"]) <= 1 / 7 + 1e-9}
    k3_holds = sum(1 for v in k3.values() if v["le_1_of_7"])

    # K4 bar
    k4 = {}
    for o, a in arts.items():
        d_b2 = drift(a, "B2_quantile_map")
        ok_ = (drift(a, "B1_per_image_z") >= 2 * d_b2
               and drift(a, "C2_robust_conformal") >= 2 * d_b2)
        k4[o] = {"passes_2x": bool(ok_), "drift_B2": round(d_b2, 4)}
    k4_count = sum(1 for v in k4.values() if v["passes_2x"])
    k4_replicated = k4_count >= 4

    # K0 derivation
    k0 = {}
    for o, a in arts.items():
        vals = {r: mixture_segf1(a, r) for r in
                ("B0_raw", "B1_per_image_z", "B2_quantile_map", "C2_robust_conformal")}
        best, worst = max(vals, key=vals.get), min(vals, key=vals.get)
        # Per-rule mixture values are recorded so tab_k0ext can print the same cells
        # it prints for the WS-1 carriers without re-deriving them elsewhere. This is
        # a recording extension only -- the frozen bars above are untouched.
        k0[o] = {"best": best, "worst": worst,
                 "spread": None if vals[worst] <= 1e-9
                 else round(vals[best] / vals[worst], 4),
                 "worst_is_zero": vals[worst] <= 1e-9,
                 "segf1_mixture_by_rule": {r: round(v, 6) for r, v in vals.items()}}

    verdict = {
        "frozen_source": "experiments/EXP-03.md (2026-08-05)",
        "n_objects": n, "training_failed_declared": failed,
        "anomalib_version": next(iter(arts.values()))["carrier"].get("anomalib_version"),
        "K1_identity_objects": k1_hits,
        "K3_per_object": k3,
        "K3_never_reaches_count": k3_holds,
        "K4_bar": {"criterion": "B1 ve C2 drifti >= 2x B2, >= 4/7 nesnede",
                   "passing_objects": k4_count,
                   "replicated": k4_replicated,
                   "per_object": k4},
        "K0_derived": k0,
    }
    out = ROOT / "results" / "exp3"
    out.mkdir(parents=True, exist_ok=True)
    (out / "verdict.json").write_text(json.dumps(verdict, indent=2), encoding="utf-8")
    print(f"K1 ozdeslik: {len(k1_hits)}/{n}  |  K3 'hic ulasmaz': {k3_holds}/{n}  |  "
          f"K4 cita: {k4_count}/{n} -> {'REPLIKE' if k4_replicated else 'REPLIKE DEGIL'}")
    print(f"K0 yayilimlari: " + ", ".join(
        f"{o}:{v['spread'] if v['spread'] else 'B2=0'}" for o, v in k0.items()))
    print("-> results/exp3/verdict.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
