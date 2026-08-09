"""WS-4 seed-band report (D-059): does any headline claim's sign flip across seeds?

Scope, fixed by D-059 before any run: seeds 42-46 x {vial, sheet_metal} x main carrier
x native x all rules. Seed 42 IS the published L3 artefact and is not re-run; seeds
43-46 come from the Colab package (results/ws4/, gated by validate_ws4_incoming.py).

One pre-registered rule, and only one: **if a claim's sign flips across seeds, the
claim is flagged and softened.** No gate, descriptive. Nothing here re-scores a
verdict; the output is a seed-band table for the headline statistics plus the list of
flags the rule produces.

Statistics deliberately match the published derivations (ws1_report.py /
make_tables.py); a variance study that measures a different statistic from the thing
it protects would protect nothing:

  K1  ClassF1 == ClassF1_always_reject identity, every rule x condition (exact).
  K3  B0 in-band count at q = 0.1%, band [0.90, 1.10]; per-condition ratio range.
  K4  drift = relative spread (max-min)/mean of ratio_to_nominal across conditions,
      averaged over the four q levels; claim signs: B2 lowest, B1/B2 >= 2, C2/B2 >= 2.
  K5  mean absolute ECE over conditions per rule; claim sign: B1 worse than B0.
  S1  SegF1 mixture proxy = 0.5*regular + 0.5*mean(shifted), from `rows`; claim signs:
      C2 > B0 and C2 > B1 on the proxy (the D-047 submission-rule ordering).

Self-check (the A-3 lesson, applied here): the proxy recomputed from `rows` must match
the artefact's stored cross_rule_mixture point to 1e-9 on every unit, or the artefact
and this script disagree about what was measured and the run is unusable.

    python scripts/ws4_report.py [--json results/ws4_verdict.json]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import utf8_stdout  # noqa: E402,F401

ROOT = Path(__file__).resolve().parents[1]

OBJECTS = ["vial", "sheet_metal"]
SEEDS = [42, 43, 44, 45, 46]
RULES = ["B0_raw", "B1_per_image_z", "B2_quantile_map", "C2_robust_conformal"]
SHORT = {"B0_raw": "B0", "B1_per_image_z": "B1",
         "B2_quantile_map": "B2", "C2_robust_conformal": "C2"}
Q_PRIMARY = "0.001"
RATIO_FLOOR = 1e-6
K3_BAND = (0.90, 1.10)
K4_FACTOR = 2.0
PROXY_GATE = 1e-9


def load(obj: str, seed: int) -> dict:
    p = (ROOT / "results" / f"shootout_{obj}_L3.json" if seed == 42
         else ROOT / "results" / "ws4" / f"shootout_{obj}_s{seed}.json")
    if not p.exists():
        raise SystemExit(f"MISSING unit: {p} -- WS-4 is 10 artefacts or it is not WS-4")
    return json.loads(p.read_text(encoding="utf-8"))


# ------------------------------------------------------- statistics (match ws1_report)

def k3_stats(d: dict) -> dict:
    cov = d["rules"]["B0_raw"]["coverage"][Q_PRIMARY]
    ratios = [cov[c]["ratio_to_nominal"] for c in d["conditions"]]
    n_in = sum(1 for r in ratios if K3_BAND[0] <= r <= K3_BAND[1])
    return {"in_band": n_in, "n_conditions": len(ratios),
            "ratio_min": min(ratios), "ratio_max": max(ratios)}


def k4_stat(d: dict, rule: str) -> float | None:
    cov = d["rules"].get(rule, {}).get("coverage")
    if not cov:
        return None
    conds = d["conditions"]
    vals = []
    for q in cov:
        v = [cov[q][c]["ratio_to_nominal"] for c in conds]
        mean = sum(v) / len(v)
        if mean > 1e-12:
            vals.append((max(v) - min(v)) / mean)
    return sum(vals) / len(vals) if vals else None


def k1_identity(d: dict) -> bool:
    for rule, payload in d["rules"].items():
        if rule == "_selfcheck":
            continue
        for c, row in payload["rows"].items():
            if row["ClassF1"] != row["ClassF1_always_reject"]:
                return False
    return True


def mean_ece(d: dict, rule: str) -> float:
    rows = d["rules"][rule]["rows"]
    return sum(rows[c]["ECE"] for c in d["conditions"]) / len(d["conditions"])


def proxy(d: dict, rule: str) -> float:
    rows = d["rules"][rule]["rows"]
    shifted = [c for c in d["conditions"] if c != "regular"]
    return (0.5 * rows["regular"]["SegF1_micro"]
            + 0.5 * sum(rows[c]["SegF1_micro"] for c in shifted) / len(shifted))


def proxy_selfcheck(d: dict, name: str) -> float:
    """Recompute B0-minus-rule mixture deltas from rows; compare to stored points."""
    worst = 0.0
    for other, stored in d["cross_rule_mixture"].items():
        if other == "B3_global_affine":
            continue
        mine = proxy(d, "B0_raw") - proxy(d, other)
        diff = abs(mine - stored["point"])
        worst = max(worst, diff)
        if diff > PROXY_GATE:
            raise SystemExit(
                f"SELF-CHECK FAILED on {name}/{other}: proxy from rows differs from the "
                f"stored cross_rule_mixture point by {diff:.3e} (> {PROXY_GATE:.0e}). "
                f"The artefact and this script disagree about the measurement; "
                f"the unit is unusable until explained.")
    return worst


# ------------------------------------------------------------------ claims and bands

def unit_stats(d: dict) -> dict:
    drift = {SHORT[r]: k4_stat(d, r) for r in RULES}
    prox = {SHORT[r]: proxy(d, r) for r in RULES}
    ece = {SHORT[r]: mean_ece(d, r) for r in RULES}
    k3 = k3_stats(d)
    lowest = min(drift, key=lambda k: drift[k])
    return {
        "k1_identity": k1_identity(d),
        "k3": k3,
        "drift": {k: round(v, 4) for k, v in drift.items()},
        "mean_ece": {k: round(v, 6) for k, v in ece.items()},
        "proxy_segf1_mixture": {k: round(v, 6) for k, v in prox.items()},
        "b3_selfcheck": d["rules"]["_selfcheck"]["b3_vs_b0_pixel_disagreement"],
        "signs": {
            "K1_identity_holds": k1_identity(d),
            "K3_b0_zero_in_band": k3["in_band"] == 0,
            "K4_b2_lowest_drift": lowest == "B2",
            "K4_b1_ge_2x_b2": drift["B1"] / drift["B2"] >= K4_FACTOR,
            "K4_c2_ge_2x_b2": drift["C2"] / drift["B2"] >= K4_FACTOR,
            "K5_b1_ece_worse_than_b0": ece["B1"] > ece["B0"],
            "S1_c2_beats_b0_proxy": prox["C2"] > prox["B0"],
            "S1_c2_beats_b1_proxy": prox["C2"] > prox["B1"],
        },
        "k4_ratios": {"B1_over_B2": round(drift["B1"] / drift["B2"], 3),
                      "C2_over_B2": round(drift["C2"] / drift["B2"], 3)},
    }


def band(values: list[float]) -> dict:
    return {"min": min(values), "max": max(values),
            "spread": max(values) - min(values)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", type=Path, default=ROOT / "results" / "ws4_verdict.json")
    args = ap.parse_args()

    report = {
        "scope": "D-059: seeds 42-46 x {vial, sheet_metal} x dinov2_memorybank x native "
                 "x all rules; seed 42 = published L3 artefact, not re-run",
        "rule": "pre-registered, the only one: a claim whose sign flips across seeds is "
                "flagged and softened; descriptive, no gate",
        "per_object": {},
        "flags": [],
        "proxy_selfcheck_worst": 0.0,
    }

    print("=" * 78)
    print("WS-4 SEED-BAND REPORT (D-059) -- descriptive; one pre-registered rule")
    print("=" * 78)

    for obj in OBJECTS:
        per_seed = {}
        for s in SEEDS:
            d = load(obj, s)
            worst = proxy_selfcheck(d, f"{obj}_s{s}")
            report["proxy_selfcheck_worst"] = max(report["proxy_selfcheck_worst"], worst)
            per_seed[s] = unit_stats(d)

        sign_keys = per_seed[42]["signs"].keys()
        signs = {k: {s: per_seed[s]["signs"][k] for s in SEEDS} for k in sign_keys}
        consistent = {k: len(set(v.values())) == 1 for k, v in signs.items()}
        for k, ok in consistent.items():
            if not ok:
                report["flags"].append({
                    "object": obj, "claim": k,
                    "per_seed": {str(s): signs[k][s] for s in SEEDS},
                    "action": "claim must be flagged and softened in the paper (D-059)"})

        bands = {
            "k3_ratio_min": band([per_seed[s]["k3"]["ratio_min"] for s in SEEDS]),
            "k3_ratio_max": band([per_seed[s]["k3"]["ratio_max"] for s in SEEDS]),
            "k4_b1_over_b2": band([per_seed[s]["k4_ratios"]["B1_over_B2"] for s in SEEDS]),
            "k4_c2_over_b2": band([per_seed[s]["k4_ratios"]["C2_over_B2"] for s in SEEDS]),
        }
        for rule in ("B0", "B1", "B2", "C2"):
            bands[f"drift_{rule}"] = band([per_seed[s]["drift"][rule] for s in SEEDS])
            bands[f"proxy_{rule}"] = band([per_seed[s]["proxy_segf1_mixture"][rule] for s in SEEDS])
            bands[f"mean_ece_{rule}"] = band([per_seed[s]["mean_ece"][rule] for s in SEEDS])

        report["per_object"][obj] = {
            "per_seed": {str(s): per_seed[s] for s in SEEDS},
            "signs": {k: {str(s): v[s] for s in SEEDS} for k, v in signs.items()},
            "sign_consistent": consistent,
            "bands": {k: {kk: round(vv, 6) for kk, vv in v.items()}
                      for k, v in bands.items()},
        }

        print(f"\n-- {obj}  (5 seeds, native)")
        hdr = "   {:26s}".format("claim sign") + "".join(f"  s{s}" for s in SEEDS)
        print(hdr)
        for k in sign_keys:
            row = "   {:26s}".format(k) + "".join(
                f"   {'+' if signs[k][s] else '-'}" for s in SEEDS)
            print(row + ("" if consistent[k] else "   << SIGN FLIP -> flag"))
        print("   bands: "
              f"K4 B1/B2 {bands['k4_b1_over_b2']['min']:.2f}-{bands['k4_b1_over_b2']['max']:.2f}x, "
              f"C2/B2 {bands['k4_c2_over_b2']['min']:.2f}-{bands['k4_c2_over_b2']['max']:.2f}x; "
              f"drift B2 {bands['drift_B2']['min']:.3f}-{bands['drift_B2']['max']:.3f}; "
              f"proxy C2 {bands['proxy_C2']['min']:.4f}-{bands['proxy_C2']['max']:.4f}")
        print(f"   K3 B0 in-band: " + ", ".join(
            f"s{s}={per_seed[s]['k3']['in_band']}/{per_seed[s]['k3']['n_conditions']}"
            for s in SEEDS))

    print(f"\nproxy-vs-artefact self-check worst diff: "
          f"{report['proxy_selfcheck_worst']:.2e} (gate {PROXY_GATE:.0e})")
    if report["flags"]:
        print(f"\nFLAGS ({len(report['flags'])}) -- the pre-registered rule fires:")
        for fl in report["flags"]:
            print(f"  {fl['object']}: {fl['claim']}  per-seed="
                  + "".join('+' if v else '-' for v in fl['per_seed'].values()))
    else:
        print("\nFLAGS: none -- no headline sign flips across seeds 42-46")

    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nwrote {args.json.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
