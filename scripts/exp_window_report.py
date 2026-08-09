"""D-061 method window verdicts: apply the FROZEN EXP-01 / EXP-02 bars to the artefacts.

Reads results/exp_window/shootout_<obj>_expw.json (11 objects: 7 MVTec + 4 VisA) and
writes results/exp01/verdict.json + results/exp02/verdict.json. Every criterion below is
transcribed from experiments/EXP-01.md / EXP-02.md, which were frozen 2026-07-28 before
any implementation run; nothing here may loosen them.

Also reports the STRUCTURAL-IDENTITY measurements discovered at implementation time
(2026-07-31 smoke test): quantile transport maps every defect-free validation image onto
the reference distribution BY CONSTRUCTION, so (a) EXP-01's leave-one-out estimator can
only return c_o ~= 1, and (b) C4's per-image conformal thresholds are all identical,
collapsing its order statistic onto B2's pooled quantile. The verdicts quantify that
empirically rather than assuming it.

    python scripts/exp_window_report.py [--dir results/exp_window]
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "src"))
import utf8_stdout  # noqa: F401,E402  console is cp1254 here
import argparse
import json
from pathlib import Path

ROOT = _Path(__file__).resolve().parent.parent
MVTEC = ["vial", "fabric", "sheet_metal", "walnuts", "rice", "fruit_jelly", "wallplugs"]
VISA = ["visa_pcb1", "visa_candle", "visa_cashew", "visa_macaroni1"]
BAND = (0.90, 1.10)          # inherited from D-052, not re-chosen (EXP-01.md)
Q_PRIMARY, Q_SECONDARY = "0.05", "0.01"
SEGF1_FLOOR = -0.02          # paired CI must not lie entirely below this


def load(d: Path, obj: str):
    p = d / f"shootout_{obj}_expw.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def in_band(x: float) -> bool:
    return BAND[0] <= x <= BAND[1]


def cov(art, rule, q, cond):
    return art["rules"][rule]["coverage"][q][cond]["ratio_to_nominal"]


def photometric_pool(art, rule, q):
    """EXP bars pool over+underexposed; in-band means BOTH conditions in band."""
    conds = [c for c in art["conditions"] if "exposed" in c]
    if not conds:
        return None
    return all(in_band(cov(art, rule, q, c)) for c in conds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=ROOT / "results" / "exp_window")
    args = ap.parse_args()

    arts = {o: load(args.dir, o) for o in MVTEC + VISA}
    missing = [o for o, a in arts.items() if a is None]
    if missing:
        print(f"[exp_window_report] missing artefacts ({len(missing)}): {missing}")
        print("verdicts require all 11; aborting without writing.")
        return 1

    # ---------------- structural-identity measurements (both experiments)
    identity = {}
    for o in MVTEC + VISA:
        a = arts[o]
        rows = {}
        for q in (Q_PRIMARY, Q_SECONDARY):
            b2 = a["rules"]["B2_quantile_map"]["coverage"][q]["regular"]
            c4 = a["rules"]["C4_transport_conformal"]["coverage"][q]["regular"]
            b2c = a["rules"]["B2c_scalar"]["coverage"][q]["regular"]
            rows[q] = {
                "c_o": a["exp01"]["loo"][q]["c_o"],
                "thr_gap_c4_vs_b2": abs(c4["threshold"] - b2["threshold"]),
                "ratio_gap_b2c_vs_b2": abs(b2c["ratio_to_nominal"] - b2["ratio_to_nominal"]),
                "ratio_gap_c4_vs_b2": abs(c4["ratio_to_nominal"] - b2["ratio_to_nominal"]),
            }
        identity[o] = rows

    # ---------------- degeneracy: is either "new" rule distinguishable from B2 at all?
    # This is the DECISIVE reading and it was pre-recorded before any native run
    # (notes/faz6_exp_window.md, commit 7c46e39). The frozen count bars below cannot see
    # it: if B2c == B2 bit-for-bit, then B2c inherits B2's in-band counts and "passes"
    # while doing nothing. So the bars are reported verbatim AND this measurement decides
    # whether a method exists.
    max_c_dev = max(abs(r["c_o"] - 1.0) for rows in identity.values()
                    for r in rows.values())
    max_b2c_thr_gap = max(
        abs(arts[o]["rules"]["B2c_scalar"]["coverage"][q]["regular"]["threshold"]
            - arts[o]["rules"]["B2_quantile_map"]["coverage"][q]["regular"]["threshold"])
        for o in MVTEC + VISA for q in (Q_PRIMARY, Q_SECONDARY))
    max_c4_thr_gap = max(r["thr_gap_c4_vs_b2"] for rows in identity.values()
                         for r in rows.values())
    max_c4_ratio_gap = max(r["ratio_gap_c4_vs_b2"] for rows in identity.values()
                           for r in rows.values())
    degeneracy = {
        "max_abs_c_o_minus_1": max_c_dev,
        "max_threshold_gap_b2c_vs_b2": max_b2c_thr_gap,
        "max_threshold_gap_c4_vs_b2": max_c4_thr_gap,
        "max_coverage_ratio_gap_c4_vs_b2": max_c4_ratio_gap,
        "b2c_is_b2": max_b2c_thr_gap == 0.0,
        "c4_is_b2": max_c4_ratio_gap < 1e-3,
        "reading": ("Quantile transport maps every defect-free validation image onto the "
                    "reference distribution BY CONSTRUCTION, so the leave-one-out achieved "
                    "rate is exactly q and c_o is the identity: the estimator cannot see "
                    "the offset, which lives in the interaction with DEFECTIVE images. "
                    "Both new rules therefore reduce to B2 and no method exists, whatever "
                    "the count bars say."),
    }

    # ---------------- EXP-01 (B2c_scalar)
    kill_misses = []
    for o in MVTEC:
        a = arts[o]
        c_o = a["exp01"]["loo"][Q_PRIMARY]["c_o"]
        ratio = cov(a, "B2_quantile_map", Q_PRIMARY, "regular")
        # Direction of the test-measured offset vs direction the estimator implies.
        # An offset inside the band counts as "no offset to miss".
        if in_band(ratio):
            continue
        est_dir = (c_o > 1) - (c_o < 1)
        obs_dir = (ratio > 1) - (ratio < 1)
        if est_dir != obs_dir:
            kill_misses.append(o)
    exp01_killed = len(kill_misses) >= 4

    reg_in = [o for o in MVTEC if in_band(cov(arts[o], "B2c_scalar", Q_PRIMARY, "regular"))]
    pho_in = [o for o in MVTEC if photometric_pool(arts[o], "B2c_scalar", Q_PRIMARY)]
    guard_bad = [o for o in MVTEC
                 if arts[o]["exp01"]["segf1_guard"][Q_PRIMARY]["hi"] < SEGF1_FLOOR]
    exp01_success = (len(reg_in) >= 4 and len(pho_in) >= 3 and not guard_bad
                     and not exp01_killed)

    exp01 = {
        "frozen_source": "experiments/EXP-01.md (2026-07-28)",
        "q_primary": Q_PRIMARY,
        "kill": {"criterion": "estimator misses offset direction on >=4/7",
                 "misses": kill_misses, "killed": exp01_killed},
        "bars": {"regular_in_band": {"objects": reg_in, "count": len(reg_in), "bar": 4},
                 "photometric_in_band": {"objects": pho_in, "count": len(pho_in), "bar": 3},
                 "segf1_guard_violations": guard_bad},
        "verdict_by_frozen_bars": ("SUCCESS" if exp01_success
                                   else ("KILLED" if exp01_killed else "FAILED")),
        "verdict": ("DEGENERATE -- no method" if degeneracy["b2c_is_b2"]
                    else ("SUCCESS" if exp01_success
                          else ("KILLED" if exp01_killed else "FAILED"))),
        "kill_criterion_limitation": (
            "The frozen kill test compares the SIGN of c_o - 1 with the sign of the "
            "observed offset. Measured, c_o - 1 is between 1e-16 and 9e-07, so its sign is "
            "floating-point noise: on some objects noise happens to point the right way and "
            "the test records a hit for a prediction of a ~1e-14 percent correction against "
            "a ~20 percent shortfall. The criterion is therefore uninformative here and the "
            "magnitude reading in the degeneracy block decides. Reported as a declared "
            "limitation, adopted forward-looking only, NOT applied retrospectively "
            "(D-053/D-055 discipline)."),
        "structural_identity_note": (
            "B2c == B2 wherever c_o ~= 1; see the degeneracy block. A SUCCESS with c_o ~= 1 "
            "everywhere is vacuous (the correction did nothing) and must be reported as "
            "such, not as a method."),
    }

    # ---------------- EXP-02 (C4_transport_conformal)
    reg_in2 = [o for o in MVTEC
               if in_band(cov(arts[o], "C4_transport_conformal", Q_PRIMARY, "regular"))]
    pho_in2 = [o for o in MVTEC
               if photometric_pool(arts[o], "C4_transport_conformal", Q_PRIMARY)]
    visa_in = [o for o in VISA
               if in_band(cov(arts[o], "C4_transport_conformal", Q_PRIMARY, "regular"))]
    guard2_bad = [o for o in MVTEC
                  if arts[o]["exp02"]["c4_minus_c2_segf1"]["hi"] < SEGF1_FLOOR]
    reg_ok, pho_ok = len(reg_in2) >= 4, len(pho_in2) >= 3
    if reg_ok and pho_ok and not guard2_bad:
        verdict2 = "SUCCESS"
    elif not reg_ok and not pho_ok:
        verdict2 = "KILLED"          # both counts missed -> method dies (EXP-02.md)
    else:
        verdict2 = "PARTIAL"         # reported as finding, NOT as method (EXP-02.md)

    exp02 = {
        "frozen_source": "experiments/EXP-02.md (2026-07-28)",
        "q_primary": Q_PRIMARY,
        "bars": {"regular_in_band": {"objects": reg_in2, "count": len(reg_in2), "bar": 4},
                 "photometric_in_band": {"objects": pho_in2, "count": len(pho_in2), "bar": 3},
                 "visa_supporting": {"objects": visa_in, "count": len(visa_in), "bar": 2},
                 "segf1_guard_violations": guard2_bad},
        "verdict_by_frozen_bars": verdict2,
        "verdict": ("DEGENERATE -- no method" if degeneracy["c4_is_b2"] else verdict2),
        "structural_identity_note": (
            "C4's conformal layer is inert on transported validation images (all per-image "
            "thresholds identical), so C4 == B2 in coverage; see the degeneracy block. A "
            "SUCCESS here certifies B2's own q=0.05 behaviour, not a new method. The count "
            "bars pass for exactly that reason, while the pre-registered SegF1 protection "
            "against C2 fails -- which is the substantive half of the result."),
    }

    for name, payload in (("exp01", {"verdict": exp01, "degeneracy": degeneracy,
                                     "identity": identity}),
                          ("exp02", {"verdict": exp02, "degeneracy": degeneracy,
                                     "identity": identity})):
        out = ROOT / "results" / name
        out.mkdir(parents=True, exist_ok=True)
        (out / "verdict.json").write_text(json.dumps(payload, indent=2),
                                          encoding="utf-8")
        print(f"wrote results/{name}/verdict.json")

    print(f"\nEXP-01: {exp01['verdict']}  [frozen bars said: "
          f"{exp01['verdict_by_frozen_bars']}]")
    print(f"  kill misses {len(kill_misses)}/7 (bar 4), regular {len(reg_in)}/7 (bar 4), "
          f"photometric {len(pho_in)}/7 (bar 3)")
    print(f"EXP-02: {exp02['verdict']}  [frozen bars said: "
          f"{exp02['verdict_by_frozen_bars']}]")
    print(f"  regular {len(reg_in2)}/7 (bar 4), photometric {len(pho_in2)}/7 (bar 3), "
          f"VisA {len(visa_in)}/4 (bar 2), SegF1-guard violations: "
          f"{guard2_bad or 'none'}")
    print(f"\ndegeneracy (the decisive reading, pre-recorded before the runs):")
    print(f"  max |c_o - 1|                 = {max_c_dev:.3g}")
    print(f"  max |thr(B2c) - thr(B2)|      = {max_b2c_thr_gap:.3g}  "
          f"-> B2c is B2: {degeneracy['b2c_is_b2']}")
    print(f"  max |thr(C4) - thr(B2)|       = {max_c4_thr_gap:.3g}")
    print(f"  max |ratio(C4) - ratio(B2)|   = {max_c4_ratio_gap:.3g}  "
          f"-> C4 is B2: {degeneracy['c4_is_b2']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
