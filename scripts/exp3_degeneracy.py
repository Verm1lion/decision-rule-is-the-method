"""Degeneracy accounting for the third carrier (checklist B1, after Q1-AUDIT v2.0).

Three reviewer personas independently converged on the same two objections to the
EXP-03 presentation: (1) the K4 headline "7/7" contains cells where B2 never fires,
so the >=2x criterion is met vacuously there; (2) the image-level thresholds saturate
at the top of the score range, and a map compressed against a ceiling is outside the
positive-affine invariance argument of Section 3.6. This script derives BOTH facts
from the published artefacts and records them, so the restated prose and the tab_ws1
row print machine-derived numbers (D-021/D-030). The FROZEN bars of
experiments/EXP-03.md are not touched: the verdict stays exp3_report.py's; this file
only decomposes it.

    python scripts/exp3_degeneracy.py        -> results/exp3/degeneracy.json
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "src"))
import utf8_stdout  # noqa: F401,E402
import json

ROOT = _Path(__file__).resolve().parent.parent
RES = ROOT / "results" / "exp3"
MVTEC = ["vial", "fabric", "sheet_metal", "walnuts", "rice", "fruit_jelly", "wallplugs"]
QS = ("0.001", "0.005", "0.01", "0.05")
RULES5 = ("B0_raw", "B1_per_image_z", "B2_quantile_map", "B3_global_affine",
          "C2_robust_conformal")


def drift(art, rule):
    """Same statistic as exp3_report.py (frozen): mean over q of max-min coverage ratio."""
    tot = 0.0
    for q in QS:
        cov = art["rules"][rule]["coverage"][q]
        vals = [cov[c]["ratio_to_nominal"] for c in art["conditions"]]
        tot += max(vals) - min(vals)
    return tot / len(QS)


def never_fires(art, rule):
    """True iff the rule flags nothing at any q under any condition (coverage == 0)."""
    for q in QS:
        cov = art["rules"][rule]["coverage"][q]
        if any(cov[c]["ratio_to_nominal"] > 0.0 for c in art["conditions"]):
            return False
    return True


def never_rejects(il_rule):
    """Image level: no image (good or defective) ever crossed the calibrated threshold."""
    return all(v["ClassF1"] == 0.0 and v["good_accept_rate"] == 1.0
               for v in il_rule["per_condition"].values())


def main() -> int:
    arts = {o: json.loads((RES / f"shootout_{o}_exp3_efficientad.json")
                          .read_text(encoding="utf-8")) for o in MVTEC}

    # --- K4 cell decomposition (the frozen 2x bar, per object) -------------------
    cells = {}
    for o, a in arts.items():
        d2 = drift(a, "B2_quantile_map")
        d1 = drift(a, "B1_per_image_z")
        dc = drift(a, "C2_robust_conformal")
        vac = d2 == 0.0
        cells[o] = {
            "drift_B2": round(d2, 6), "drift_B1": round(d1, 6), "drift_C2": round(dc, 6),
            "vacuous": vac,
            "passes_2x": d1 >= 2 * d2 and dc >= 2 * d2,
            "live_pass": (not vac) and d1 >= 2 * d2 and dc >= 2 * d2,
            "b2_never_fires": never_fires(a, "B2_quantile_map"),
            "b0_never_fires": never_fires(a, "B0_raw"),
        }
    vac_objs = sorted(o for o, c in cells.items() if c["vacuous"])
    live = [o for o, c in cells.items() if not c["vacuous"]]
    live_pass = [o for o in live if cells[o]["live_pass"]]
    # A vacuous cell must be exactly a never-firing B2 -- if these ever diverge the
    # decomposition story is wrong and the script should fail loudly.
    assert all(cells[o]["b2_never_fires"] for o in vac_objs), vac_objs

    # --- image-level saturation ---------------------------------------------------
    sat = {}
    for o, a in arts.items():
        il = a["exp3_image_level"]
        sat[o] = {r: {"threshold": il[r]["threshold"],
                      "never_rejects": never_rejects(il[r])} for r in RULES5}
    nr_counts = {r: sum(1 for o in MVTEC if sat[o][r]["never_rejects"]) for r in RULES5}

    out = {
        "source": "results/exp3/shootout_*_exp3_efficientad.json; frozen drift "
                  "statistic of scripts/exp3_report.py (bars untouched)",
        "k4_cells": cells,
        "k4_summary": {
            "quorum_preregistered": 4,
            "n_objects": len(MVTEC),
            "passes_total": sum(1 for c in cells.values() if c["passes_2x"]),
            "vacuous_objects": vac_objs,
            "n_vacuous": len(vac_objs),
            "n_live": len(live),
            "live_passes": len(live_pass),
            "replicated_on_live_cells_alone": len(live_pass) >= 4,
        },
        "image_level_saturation": sat,
        "never_reject_counts": nr_counts,
    }
    RES.joinpath("degeneracy.json").write_text(json.dumps(out, indent=2),
                                               encoding="utf-8")
    s = out["k4_summary"]
    print(f"K4: {s['passes_total']}/7 gecti; {s['n_vacuous']} vakuoz "
          f"({', '.join(vac_objs)}); dolu hucre {s['live_passes']}/{s['n_live']} "
          f"(cita >= {s['quorum_preregistered']}) -> dolu-hucre-tek-basina replike: "
          f"{s['replicated_on_live_cells_alone']}")
    print("hic-reddetmeyen (goruntu duzeyi):",
          ", ".join(f"{r.split('_')[0]}:{n}/7" for r, n in nr_counts.items()))
    print("-> results/exp3/degeneracy.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
