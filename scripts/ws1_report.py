"""Evaluate the WS-1 carrier replication against the thresholds pre-registered in D-052/D-053.

Nothing in here chooses a threshold. Every number the verdicts turn on was fixed in
`notes/decisions.md` before the first WS-1 run, and the statistics are the same ones
`scripts/make_tables.py` computes for the published tables -- deliberately, because a
replication criterion that uses a different statistic from the thing it replicates is
not a replication criterion.

Statistics, matching make_tables.py exactly:

  K2  mean |log2(achieved/nominal)| over the photometric conditions at q = 0.1%,
      ratio floored at 1e-6.                       (table_ladder_coverage, line 337)
  K3  fraction of conditions whose ratio at q = 0.1% lands inside [0.90, 1.10].
  K4  relative spread (max-min)/mean of the ratio across conditions, averaged over
      the four nominal q levels.                    (table_drift, line 266)

B3 is excluded throughout: it makes decisions identical to B0 by construction, so
including it would double-count one rule. The `_selfcheck` block measures how identical,
and that is reported separately.

Usage:  python scripts/ws1_report.py [--json results/ws1_verdicts.json]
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
WS1 = ROOT / "results" / "ws1"

CARRIERS = ["padim", "patchcore_wrn50"]
OBJECTS = ["vial", "sheet_metal", "wallplugs"]
RUNGS = ["256sq", "L1", "L2", "native"]

# B3 omitted on purpose -- identical decisions to B0 (see module docstring).
RULES = ["B0_raw", "B1_per_image_z", "B2_quantile_map", "C2_robust_conformal"]
SHORT = {"B0_raw": "B0", "B1_per_image_z": "B1",
         "B2_quantile_map": "B2", "C2_robust_conformal": "C2"}

Q_PRIMARY = "0.001"          # q = 0.1%, the level K2 and K3 are defined at
RATIO_FLOOR = 1e-6           # make_tables.py:264,337
K3_BAND = (0.90, 1.10)       # D-052, "fixed here and not revisited"
K3_GATE = 1.0 / 7.0          # D-053 revised primary gate, B0 only
K4_FACTOR = 2.0              # D-052, deliberately not the >=5x our carrier shows
K2_MARGIN = 0.10             # D-053 added condition
B3_EQUIV_CEILING = 1e-4      # same ceiling run_shootout.py asserts on


# --------------------------------------------------------------------------- loading

def load_all() -> dict:
    """Return {(obj, carrier, rung): payload} for every WS-1 unit found on disk."""
    out = {}
    for obj in OBJECTS:
        for car in CARRIERS:
            for rung in RUNGS:
                p = WS1 / f"shootout_{obj}_{rung}_{car}.json"
                if p.exists():
                    out[(obj, car, rung)] = json.loads(p.read_text(encoding="utf-8"))
    return out


def rungs_by_size(data: dict, obj: str, car: str) -> list[str]:
    """Rung names sorted by actual evaluated megapixels.

    Sorted by measurement rather than by name: the ladder labels are not in size order
    (L1 is ~0.16 MP, L2 ~0.66 MP), and "lowest"/"highest level" in D-052 mean resolution.
    """
    present = [(data[(obj, car, r)]["eval_mp"], r) for r in RUNGS if (obj, car, r) in data]
    return [r for _, r in sorted(present)]


# ----------------------------------------------------------------- statistics (shared)

def k2_stat(d: dict, rule: str) -> float | None:
    """Mean |log2(achieved/nominal)| over conditions at q=0.1%."""
    cov = d["rules"].get(rule, {}).get("coverage", {}).get(Q_PRIMARY)
    if not cov:
        return None
    conds = d["conditions"]
    return sum(abs(math.log2(max(cov[c]["ratio_to_nominal"], RATIO_FLOOR)))
               for c in conds) / len(conds)


def k3_inband(d: dict, rule: str) -> tuple[float, int, int] | None:
    """(fraction, n_in_band, n_conditions) inside [0.90, 1.10] at q=0.1%."""
    cov = d["rules"].get(rule, {}).get("coverage", {}).get(Q_PRIMARY)
    if not cov:
        return None
    conds = d["conditions"]
    n = sum(1 for c in conds if K3_BAND[0] <= cov[c]["ratio_to_nominal"] <= K3_BAND[1])
    return n / len(conds), n, len(conds)


def k4_stat(d: dict, rule: str) -> float | None:
    """Relative spread (max-min)/mean of the ratio, averaged over the four q levels."""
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


# ------------------------------------------------------------------------------ K2

def eval_k2(data: dict, car: str) -> dict:
    """argmin flip between the lowest and highest resolution rung, per object.

    Two margin definitions are computed. The verdict uses D-053's, which is the one that
    was pre-registered:

      margin_ok      (VERDICT)   winner's margin >= 10% of the LARGEST statistic at that
                                 end. Defective -- the bar is set by the worst rule, so a
                                 single blown-up rule raises it for everyone.
      margin_ok_top2 (SENSITIVITY) (runner_up - winner)/runner_up >= 10%. The corrected
                                 normaliser, valid going FORWARD only (D-055).

    The corrected definition is not applied here. It changes a verdict, which is precisely
    why rewriting a criterion after seeing the numbers it failed on is not available to us.
    """
    per_obj = {}
    for obj in OBJECTS:
        order = rungs_by_size(data, obj, car)
        if len(order) < 2:
            per_obj[obj] = {"verdict": "no data"}
            continue
        lo_r, hi_r = order[0], order[-1]
        ends = {}
        for tag, rung in (("lo", lo_r), ("hi", hi_r)):
            d = data[(obj, car, rung)]
            st = {r: k2_stat(d, r) for r in RULES}
            st = {k: v for k, v in st.items() if v is not None}
            ranked = sorted(st, key=lambda r: st[r])
            winner, runner = ranked[0], ranked[1]
            largest = max(st.values())
            margin = st[runner] - st[winner]
            top2 = margin / st[runner] if st[runner] > 1e-12 else 0.0
            ends[tag] = {
                "rung": rung, "mp": round(d["eval_mp"], 3),
                "stat": {SHORT[k]: round(v, 4) for k, v in st.items()},
                "rank": [SHORT[r] for r in ranked],
                "winner": SHORT[winner],
                "margin": round(margin, 4),
                "margin_needed": round(K2_MARGIN * largest, 4),
                "margin_ok": margin >= K2_MARGIN * largest,
                "top2_relative": round(top2, 4),
                "margin_ok_top2": top2 >= K2_MARGIN,
            }

        flip = ends["lo"]["winner"] != ends["hi"]["winner"]
        # "drops >=2 rank positions" -- the low-level winner's rank at the high end.
        drop = ends["hi"]["rank"].index(ends["lo"]["winner"])

        def verdict(key: str) -> str:
            decisive = ends["lo"][key] and ends["hi"][key]
            if flip and decisive:
                return "replicated"
            if flip:
                return "partial (flip, margin below 10%)"
            if drop >= 2:
                return "partial (no flip, winner drops >=2 ranks)"
            return "refuted"

        per_obj[obj] = {"verdict": verdict("margin_ok"), "flip": flip,
                        "verdict_top2": verdict("margin_ok_top2"),
                        "winner_drop_ranks": drop, "lo": ends["lo"], "hi": ends["hi"]}

    alt = {o: {"verdict": v.get("verdict_top2", "no data")} for o, v in per_obj.items()}
    return {
        "per_object": per_obj,
        "overall": tally(per_obj),
        "sensitivity": {
            "corrected_normaliser": "(runner_up - winner)/runner_up >= 10%",
            "alt_overall": tally(alt),
            "note": "disclosed per D-055; forward-looking definition only, NOT applied here",
        },
    }


# ------------------------------------------------------------------------------ K3

def eval_k3(data: dict, car: str, rung: str = "native") -> dict:
    """Primary gate is B0 only (D-053). B1/B2/C2 are reported as a spread, not a gate.

    Two things are measured alongside the literal gate, both flagged rather than folded in:

    `alt_verdict` -- D-053 wrote the gate as the fraction 1/7, which silently assumes the
    7-condition objects. `sheet_metal` and `wallplugs` have 6 conditions, so a single
    in-band condition gives 1/6 = 0.167 and fails a gate that the same single condition
    would pass at 1/7 = 0.143. Whether that was intended is the auditor's call, not mine,
    so both readings are computed and neither is presented as the answer.

    `b0_shift_split` -- POST-HOC, not pre-registered. Splits B0's in-band count into the
    shifted and unshifted conditions, because the paper's claim is about behaviour under
    illumination shift and the pooled count mixes the two.
    """
    per_obj, spread_pairs = {}, []
    for obj in OBJECTS:
        key = (obj, car, rung)
        if key not in data:
            per_obj[obj] = {"verdict": "no data"}
            continue
        d = data[key]
        frac = {}
        for r in RULES:
            got = k3_inband(d, r)
            if got:
                frac[SHORT[r]] = {"fraction": round(got[0], 4),
                                  "in_band": got[1], "n_conditions": got[2]}
                if r != "B0_raw":
                    spread_pairs.append(got[0])
        b0 = frac.get("B0", {})
        b0f, b0n = b0.get("fraction"), b0.get("in_band")

        cov = d["rules"]["B0_raw"]["coverage"][Q_PRIMARY]
        shifted = [c for c in d["conditions"] if c.startswith("shift")]
        plain = [c for c in d["conditions"] if not c.startswith("shift")]
        in_band = lambda cs: sum(  # noqa: E731
            1 for c in cs if K3_BAND[0] <= cov[c]["ratio_to_nominal"] <= K3_BAND[1])

        per_obj[obj] = {
            "fraction": frac,
            "b0_fraction": b0f,
            "verdict": "replicated" if (b0f is not None and b0f <= K3_GATE) else "refuted",
            "alt_verdict": "replicated" if (b0n is not None and b0n <= 1) else "refuted",
            "b0_shift_split": {
                "shifted_in_band": in_band(shifted), "n_shifted": len(shifted),
                "unshifted_in_band": in_band(plain), "n_unshifted": len(plain),
            },
        }
    alt = {o: {"verdict": v.get("alt_verdict", "no data")} for o, v in per_obj.items()}
    return {
        "gate": f"B0 in-band fraction <= {K3_GATE:.4f} (1/7)",
        "per_object": per_obj,
        "overall": tally(per_obj),
        "sensitivity": {
            "alt_gate": "at most one in-band condition (1/7 read as a count, not a ratio)",
            "alt_overall": tally(alt),
            "note": "disclosed for auditor ruling; the literal gate above is the verdict",
        },
        "non_b0_spread": {
            "min": round(min(spread_pairs), 4) if spread_pairs else None,
            "max": round(max(spread_pairs), 4) if spread_pairs else None,
            "n_pairs": len(spread_pairs),
            "note": "reported, not a gate (D-053): object-to-object unpredictability",
        },
    }


# ------------------------------------------------------------------------------ K4

def eval_k4(data: dict, car: str, rung: str = "native") -> dict:
    per_obj = {}
    for obj in OBJECTS:
        key = (obj, car, rung)
        if key not in data:
            per_obj[obj] = {"verdict": "no data"}
            continue
        d = data[key]
        st = {SHORT[r]: k4_stat(d, r) for r in RULES}
        st = {k: v for k, v in st.items() if v is not None}
        b2 = st.get("B2")
        lowest = min(st, key=lambda k: st[k]) if st else None
        if b2 is None or b2 <= 0:
            per_obj[obj] = {"verdict": "no data", "drift": st}
            continue
        r_b1, r_c2 = st["B1"] / b2, st["C2"] / b2
        ok = r_b1 >= K4_FACTOR and r_c2 >= K4_FACTOR
        per_obj[obj] = {
            "drift": {k: round(v, 4) for k, v in st.items()},
            "lowest_drift_rule": lowest,
            "B1_over_B2": round(r_b1, 3), "C2_over_B2": round(r_c2, 3),
            "verdict": "replicated" if ok else
                       ("refuted" if lowest != "B2" else "partial (B2 lowest, <2x)"),
        }
    return {"per_object": per_obj, "overall": tally(per_obj)}


# --------------------------------------------------------------------------- verdicts

def tally(per_obj: dict) -> str:
    """>=2 of 3 objects decides, as every D-052 criterion specifies."""
    vs = [v["verdict"] for v in per_obj.values()]
    n_rep = sum(1 for v in vs if v == "replicated")
    n_part = sum(1 for v in vs if v.startswith("partial"))
    if n_rep >= 2:
        return f"REPLICATED ({n_rep}/3 objects)"
    if n_rep + n_part >= 2:
        return f"PARTIAL ({n_rep} replicated + {n_part} partial of 3)"
    return f"REFUTED ({n_rep} replicated + {n_part} partial of 3)"


# ------------------------------------------------------- observations (not pre-registered)

def eval_b3_equivalence(data: dict) -> dict:
    """K5's self-check across the WS-1 carriers. An observation, not a D-052 criterion."""
    worst, rows = 0.0, []
    for (obj, car, rung), d in sorted(data.items()):
        v = d["rules"].get("_selfcheck", {}).get("b3_vs_b0_pixel_disagreement")
        if v is None:
            continue
        worst = max(worst, v)
        rows.append({"object": obj, "carrier": car, "rung": rung, "disagreement": v})
    return {"n_units": len(rows), "max_disagreement": worst,
            "ceiling": B3_EQUIV_CEILING, "all_within_ceiling": worst <= B3_EQUIV_CEILING}


def eval_mixture(data: dict, rung: str = "native") -> dict:
    """Paired scene-bootstrap intervals on the mixture axis, as stored by run_shootout."""
    rows = []
    for obj in OBJECTS:
        for car in CARRIERS:
            d = data.get((obj, car, rung))
            if not d:
                continue
            for rn, v in d.get("cross_rule_mixture", {}).items():
                rows.append({"object": obj, "carrier": car, "rule": SHORT.get(rn, rn),
                             "point": v["point"], "lo": v["lo"], "hi": v["hi"],
                             "excludes_zero": v["excludes_zero"]})
    sig = [r for r in rows if r["excludes_zero"]]
    return {"n_comparisons": len(rows), "n_significant": len(sig), "significant": sig,
            "note": "NOT pre-registered as a WS-1 criterion; reported so the set is complete"}


# ------------------------------------------------------------------------------ output

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", type=Path, default=ROOT / "results" / "ws1_verdicts.json")
    args = ap.parse_args()

    data = load_all()
    expected = len(OBJECTS) * len(CARRIERS) * len(RUNGS)
    print("=" * 78)
    print(f"WS-1 REPLICATION REPORT   ({len(data)}/{expected} units on disk)")
    print("criteria pre-registered in D-052, revised by D-053 -- not chosen here")
    print("=" * 78)
    if len(data) < expected:
        missing = [f"{o}/{c}/{r}" for o in OBJECTS for c in CARRIERS for r in RUNGS
                   if (o, c, r) not in data]
        print(f"\n  MISSING: {', '.join(missing)}")

    report = {"n_units": len(data), "expected_units": expected, "carriers": {}}

    for car in CARRIERS:
        k2, k3, k4 = eval_k2(data, car), eval_k3(data, car), eval_k4(data, car)
        report["carriers"][car] = {"K2": k2, "K3": k3, "K4": k4}

        print(f"\n{'=' * 78}\nCARRIER: {car}\n{'=' * 78}")

        print("\n-- K2  rule ordering reverses with resolution? "
              "(argmin flip, lowest vs highest rung)")
        for obj, v in k2["per_object"].items():
            if v["verdict"] == "no data":
                print(f"   {obj:12s} no data")
                continue
            lo, hi = v["lo"], v["hi"]
            print(f"   {obj:12s} {lo['rung']:>6s} ({lo['mp']:.2f}MP) win={lo['winner']:2s} "
                  f"rank={'>'.join(lo['rank'])}  margin={lo['margin']:.3f}"
                  f"{'' if lo['margin_ok'] else ' (<10%)'}")
            print(f"   {'':12s} {hi['rung']:>6s} ({hi['mp']:.2f}MP) win={hi['winner']:2s} "
                  f"rank={'>'.join(hi['rank'])}  margin={hi['margin']:.3f}"
                  f"{'' if hi['margin_ok'] else ' (<10%)'}")
            print(f"   {'':12s} top-2 relative: lo={lo['top2_relative']:.1%} "
                  f"hi={hi['top2_relative']:.1%}")
            print(f"   {'':12s} -> {v['verdict']}"
                  f"   [corrected normaliser: {v['verdict_top2']}]")
        print(f"   OVERALL K2: {k2['overall']}")
        print(f"   [sensitivity] {k2['sensitivity']['corrected_normaliser']}: "
              f"{k2['sensitivity']['alt_overall']}")

        print(f"\n-- K3  does any rule hit nominal? "
              f"(B0 in-band fraction <= 1/7 = {K3_GATE:.3f}, at native)")
        for obj, v in k3["per_object"].items():
            if v["verdict"] == "no data":
                print(f"   {obj:12s} no data")
                continue
            cells = "  ".join(f"{r}={v['fraction'][r]['in_band']}/"
                              f"{v['fraction'][r]['n_conditions']}"
                              for r in ("B0", "B1", "B2", "C2") if r in v["fraction"])
            print(f"   {obj:12s} {cells:44s} -> {v['verdict']}")
        sp, sens = k3["non_b0_spread"], k3["sensitivity"]
        print(f"   OVERALL K3: {k3['overall']}")
        print(f"   non-B0 in-band spread over {sp['n_pairs']} pairs: "
              f"{sp['min']:.2f} to {sp['max']:.2f}  (reported, not a gate)")
        print(f"   [sensitivity] 1/7 read as a count instead: {sens['alt_overall']}")
        sh_i = sum(v["b0_shift_split"]["shifted_in_band"]
                   for v in k3["per_object"].values() if "b0_shift_split" in v)
        sh_n = sum(v["b0_shift_split"]["n_shifted"]
                   for v in k3["per_object"].values() if "b0_shift_split" in v)
        pl_i = sum(v["b0_shift_split"]["unshifted_in_band"]
                   for v in k3["per_object"].values() if "b0_shift_split" in v)
        pl_n = sum(v["b0_shift_split"]["n_unshifted"]
                   for v in k3["per_object"].values() if "b0_shift_split" in v)
        print(f"   [POST-HOC, not pre-registered] B0 in-band {sh_i}/{sh_n} shifted "
              f"vs {pl_i}/{pl_n} unshifted conditions")

        print(f"\n-- K4  is per-image affine insufficient? "
              f"(B1 and C2 each >= {K4_FACTOR:g}x B2 drift, at native)")
        for obj, v in k4["per_object"].items():
            if v["verdict"] == "no data":
                print(f"   {obj:12s} no data")
                continue
            dr = "  ".join(f"{k}={v['drift'][k]:.3f}" for k in ("B0", "B1", "B2", "C2")
                           if k in v["drift"])
            print(f"   {obj:12s} {dr}")
            print(f"   {'':12s} lowest={v['lowest_drift_rule']}  "
                  f"B1/B2={v['B1_over_B2']:.2f}x  C2/B2={v['C2_over_B2']:.2f}x "
                  f"-> {v['verdict']}")
        print(f"   OVERALL K4: {k4['overall']}")

    b3 = eval_b3_equivalence(data)
    mix = eval_mixture(data)
    report["observations"] = {"b3_equivalence": b3, "mixture_axis": mix}

    print(f"\n{'=' * 78}\nOBSERVATIONS (not pre-registered WS-1 criteria)\n{'=' * 78}")
    print(f"\n-- B3 == B0 self-check across all {b3['n_units']} units")
    print(f"   max pixel disagreement {b3['max_disagreement']:.2e} "
          f"(ceiling {b3['ceiling']:.0e}) -> "
          f"{'within' if b3['all_within_ceiling'] else 'EXCEEDS'}")
    print(f"\n-- mixture axis, paired scene bootstrap, native rung")
    print(f"   {mix['n_significant']} of {mix['n_comparisons']} intervals exclude zero")
    for r in mix["significant"]:
        print(f"     {r['object']:12s} {r['carrier']:16s} {r['rule']:3s} "
              f"{r['point']:+.4f}  [{r['lo']:+.4f}, {r['hi']:+.4f}]")

    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nwrote {args.json.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
