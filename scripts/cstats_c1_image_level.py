"""C1 (D-071 item 1): image-level quantile calibration on the MAIN carrier.

Mirrors the third carrier's pre-registered secondary output (run_shootout.py's
exp3_image_level block) on the DINOv2 memory-bank carrier, from the --cstats
artefacts: threshold = quantile of validation image-max scores at 0.95 (primary;
0.90 / 0.99 declared sensitivity), per rule; per-condition ClassF1 and good-part
acceptance rate. Descriptive; both outcomes publish (D-071).

    python scripts/cstats_c1_image_level.py   -> results/cstats/c1_image_level.json
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "src"))
import utf8_stdout  # noqa: F401,E402
import json

import numpy as np

ROOT = _Path(__file__).resolve().parent.parent
CD = ROOT / "results" / "cstats"
MVTEC = ["vial", "fabric", "sheet_metal", "walnuts", "rice", "fruit_jelly", "wallplugs"]
RULES = ("B0_raw", "B1_per_image_z", "B2_quantile_map", "B3_global_affine",
         "C2_robust_conformal")
QS_IMG = (0.90, 0.95, 0.99)     # 0.95 primary (same as the third carrier's block)


def main() -> int:
    out = {"declared_in": "notes/decisions.md D-071 item 1 (0.95 primary, "
                          "0.90/0.99 sensitivity)", "objects": {}}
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
            vim = np.asarray(r["val_img_max"], dtype=float)
            rec[rn] = {}
            for qi in QS_IMG:
                thr = float(np.quantile(vim, qi))
                per_cond = {}
                for c, scn in r["per_scene"].items():
                    st = list(scn.values())
                    tp = sum(1 for s in st if s["label"] and s["image_score"] > thr)
                    fp = sum(1 for s in st if not s["label"] and s["image_score"] > thr)
                    fn = sum(1 for s in st if s["label"] and s["image_score"] <= thr)
                    good = sum(1 for s in st if not s["label"])
                    den = 2 * tp + fp + fn
                    per_cond[c] = {
                        "ClassF1": (2 * tp / den) if den else 1.0,
                        "good_accept_rate": ((good - fp) / good) if good else None,
                    }
                rec[rn][f"q{qi:.2f}"] = {"threshold": thr, "per_condition": per_cond}
        out["objects"][obj] = rec
    if missing:
        out["missing_objects"] = missing

    CD.joinpath("c1_image_level.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8")

    # Console digest: regular-condition ClassF1 at the primary quantile + never-reject
    # count, per rule, so the outcome is visible at a glance.
    n_obj = len(out["objects"])
    print(f"[c1] {n_obj}/7 nesne" + (f" (eksik: {missing})" if missing else ""))
    for rn in RULES:
        f1s, nr = [], 0
        for obj, rec in out["objects"].items():
            pc = rec[rn]["q0.95"]["per_condition"]
            f1s.append(pc.get("regular", {}).get("ClassF1"))
            if all(v["ClassF1"] == 0.0 and v["good_accept_rate"] == 1.0
                   for v in pc.values()):
                nr += 1
        f1txt = ", ".join(f"{x:.3f}" if x is not None else "-" for x in f1s)
        print(f"  {rn:20s} q=0.95 regular ClassF1: [{f1txt}]  hic-reddetmeyen: {nr}/{n_obj}")
    print("-> results/cstats/c1_image_level.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
