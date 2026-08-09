"""Evaluate WS-2: which findings travel to VisA, and which cannot even be asked there.

Four objects, two resolutions, one illumination condition. That last fact bounds honesty:
K5's headline on MVTec AD 2 is the collapse of ECE's spread ACROSS CONDITIONS, and VisA has
one condition, so that claim cannot be tested here at all -- only the absolute-level half
(is B1's ECE worse than B0's?) travels. Stated per finding:

  K1  ClassF1(B0) vs the always-reject line 2p/(1+p), with the measured confusion counts
      -- the equality AND the behaviour, both directly checkable now that counts ship.
  K3  achieved/nominal FP-area ratio at q=0.1%, B0, native: does the miscalibration exist
      with no illumination shift at all?
  K2p rule ordering by SegF1 (regular axis) at 256^2 vs native: does the ordering move
      with resolution on a second dataset?
  K5p absolute ECE, B1 vs B0 (partial form; the spread form is untestable here).

    python scripts/ws2_verdict.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import utf8_stdout  # noqa: F401,E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"

OBJECTS = ["visa_pcb1", "visa_candle", "visa_cashew", "visa_macaroni1"]
RULES = ["B0_raw", "B1_per_image_z", "B2_quantile_map", "C2_robust_conformal"]
SHORT = {"B0_raw": "B0", "B1_per_image_z": "B1", "B2_quantile_map": "B2",
         "C2_robust_conformal": "C2"}
TOL = 5e-4


def unit(obj: str, tag: str) -> dict | None:
    p = RES / "ws2" / f"shootout_{obj}{tag}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def main() -> int:
    out = {"objects": {}}
    print("=" * 88)
    print("WS-2 VERDICT -- four VisA objects, single condition, 256^2 and native")
    print("=" * 88)

    k1_exact, k1_reject, k3_ratios, k2_flips, k5_worse = [], [], [], [], []

    for obj in OBJECTS:
        nat, sq = unit(obj, "ws2_native"), unit(obj, "ws2_256sq")
        if not nat or not sq:
            print(f"\n{obj:16s} MISSING ({'native ' if not nat else ''}"
                  f"{'256sq' if not sq else ''})")
            continue
        row = nat["rules"]["B0_raw"]["rows"]["regular"]
        triv = row["ClassF1_always_reject"]
        exact = abs(row["ClassF1"] - triv) < TOL
        rejects_all = row["n_good_accepted"] == 0
        k1_exact.append(exact)
        k1_reject.append(rejects_all)

        cov = nat["rules"]["B0_raw"]["coverage"]["0.001"]["regular"]["ratio_to_nominal"]
        k3_ratios.append((obj, cov))

        def order(d):
            seg = {r: d["rules"][r]["rows"]["regular"]["SegF1_micro"] for r in RULES}
            return sorted(seg, key=lambda r: -seg[r]), seg
        o_nat, seg_nat = order(nat)
        o_sq, seg_sq = order(sq)
        flip = o_nat[0] != o_sq[0]
        k2_flips.append(flip)

        e0 = nat["rules"]["B0_raw"]["rows"]["regular"]["ECE"]
        e1 = nat["rules"]["B1_per_image_z"]["rows"]["regular"]["ECE"]
        k5_worse.append(e1 > e0)

        print(f"\n{obj:16s} (native {nat['eval_size']}, {nat['n_scenes']} scenes)")
        print(f"   K1  ClassF1={row['ClassF1']:.4f} vs trivial={triv:.4f} "
              f"{'EXACT' if exact else 'differs'};  good accepted="
              f"{row['n_good_accepted']}/{row['n_good_accepted'] + row['class_fp']}, "
              f"missed={row['n_anomalous_missed']}"
              f"  -> {'rejects everything' if rejects_all else 'ACCEPTS good images'}")
        print(f"   K3  B0 achieved/nominal @q=0.1%, native, NO shift: {cov:.2f}x")
        print(f"   K2p 256sq order {'>'.join(SHORT[r] for r in o_sq)}  "
              f"(top {seg_sq[o_sq[0]]:.3f})   native {'>'.join(SHORT[r] for r in o_nat)}  "
              f"(top {seg_nat[o_nat[0]]:.3f})   winner-flip: {flip}")
        print(f"   K5p ECE B0={e0:.4f}  B1={e1:.4f}  "
              f"{'B1 worse' if e1 > e0 else 'B1 better'}")

        out["objects"][obj] = {
            "k1": {"class_f1": row["ClassF1"], "trivial": triv, "exact": exact,
                   "n_good_accepted": row["n_good_accepted"],
                   "n_anomalous_missed": row["n_anomalous_missed"]},
            "k3_ratio_q001_native": cov,
            "k2_order_256sq": [SHORT[r] for r in o_sq],
            "k2_order_native": [SHORT[r] for r in o_nat],
            "k2_winner_flip": flip,
            "k5_ece_b0": e0, "k5_ece_b1": e1,
        }

    n = len(out["objects"])
    print("\n" + "=" * 88)
    print(f"K1  exact identity on {sum(k1_exact)}/{n}; rejects-everything on "
          f"{sum(k1_reject)}/{n}")
    print(f"K3  miscalibrated WITHOUT any shift: ratios "
          f"{', '.join(f'{o.split(chr(95))[1]}={r:.2f}x' for o, r in k3_ratios)}")
    print(f"K2p winner flips with resolution on {sum(k2_flips)}/{n}")
    print(f"K5p B1's absolute ECE worse than B0's on {sum(k5_worse)}/{n} "
          f"(the spread-collapse half of K5 is untestable here: one condition)")

    out["summary"] = {
        "n_objects": n,
        "k1_exact": sum(k1_exact), "k1_rejects_all": sum(k1_reject),
        "k2_winner_flips": sum(k2_flips), "k5_b1_worse": sum(k5_worse),
        "note": "K5 spread-collapse and all illumination findings untestable on VisA "
                "(single condition); absence here is study design, not evidence",
    }
    p = RES / "ws2_verdict.json"
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nwrote {p.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
