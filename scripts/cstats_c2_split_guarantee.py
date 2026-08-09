"""C2 (D-071 item 2): the split-level guarantee, measured.

Section 6.3 proves the per-image distribution-free guarantee hits a 2-5% violation
floor with 19-48 validation images and leaves the split-level form as an untested
way out. This script measures that form from the --cstats artefacts: at each rule's
PUBLISHED coverage threshold (the same tq the paper's coverage tables use, including
C2's conformal order statistic), the achieved SPLIT-level marginal false-positive
area rate per condition, under both declared weightings:

  per-image mean : mean of per-scene flagged-normal fractions (the paper's existing
                   coverage statistic, restated for comparability)
  pixel-pooled   : sum(rate_i * n_normal_i) / sum(n_normal_i) -- the split-wide
                   marginal rate a factory alarm budget actually constrains

Reported as achieved/nominal per condition at q in {0.001, 0.005, 0.01, 0.05}.
Descriptive, no bar (D-071). The exchangeability guarantee predicts <= q in
expectation on the calibration-like `regular` condition only; shift breaks it, and
whatever the numbers show is the result.

    python scripts/cstats_c2_split_guarantee.py -> results/cstats/c2_split_guarantee.json
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "src"))
import utf8_stdout  # noqa: F401,E402
import json

ROOT = _Path(__file__).resolve().parent.parent
CD = ROOT / "results" / "cstats"
MVTEC = ["vial", "fabric", "sheet_metal", "walnuts", "rice", "fruit_jelly", "wallplugs"]
RULES = ("B0_raw", "B1_per_image_z", "B2_quantile_map", "B3_global_affine",
         "C2_robust_conformal")
QS = ("0.001", "0.005", "0.01", "0.05")


def main() -> int:
    out = {"declared_in": "notes/decisions.md D-071 item 2", "objects": {}}
    missing = []
    for obj in MVTEC:
        p = CD / f"cstats_{obj}.json"
        if not p.exists():
            missing.append(obj)
            continue
        cs = json.loads(p.read_text(encoding="utf-8"))
        rec = {}
        for rn in RULES:
            r = cs["rules"][rn]
            rec[rn] = {}
            for q in QS:
                rates = r["per_scene_rates"].get(q, {})
                per_cond = {}
                for c, by_sid in rates.items():
                    n_of = {sid: r["per_scene"][c][sid]["n_normal"] for sid in by_sid}
                    tot_n = sum(n_of.values())
                    pooled = (sum(by_sid[sid] * n_of[sid] for sid in by_sid) / tot_n
                              if tot_n else None)
                    mean = (sum(by_sid.values()) / len(by_sid)) if by_sid else None
                    per_cond[c] = {
                        "achieved_mean_over_images": mean,
                        "achieved_pixel_pooled": pooled,
                        "ratio_mean": (mean / float(q)) if mean is not None else None,
                        "ratio_pooled": (pooled / float(q)) if pooled is not None else None,
                    }
                rec[rn][q] = {"threshold": r["coverage_thresholds"][q],
                              "per_condition": per_cond}
        out["objects"][obj] = rec
    if missing:
        out["missing_objects"] = missing

    CD.joinpath("c2_split_guarantee.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8")

    # Digest: C2's conformal rule on `regular` (where exchangeability should hold):
    # pooled achieved/nominal at each q, and the max pooled ratio under shift.
    print(f"[c2] {len(out['objects'])}/7 nesne"
          + (f" (eksik: {missing})" if missing else ""))
    for obj, rec in out["objects"].items():
        row = rec["C2_robust_conformal"]
        regs, worst = [], 0.0
        for q in QS:
            pc = row[q]["per_condition"]
            rr = pc.get("regular", {}).get("ratio_pooled")
            regs.append(f"{rr:.2f}" if rr is not None else "-")
            for c, v in pc.items():
                if c != "regular" and v["ratio_pooled"] is not None:
                    worst = max(worst, v["ratio_pooled"])
        print(f"  {obj:12s} C2 regular pooled ratio @q: [{', '.join(regs)}]  "
              f"shift-worst: {worst:.1f}x")
    print("-> results/cstats/c2_split_guarantee.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
