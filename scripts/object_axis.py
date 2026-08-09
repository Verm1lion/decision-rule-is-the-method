"""Emit every object-axis number the Results section quotes, as one artefact.

D-021/D-030: no scalar is typed into the manuscript by hand. The Results section makes
claims of the form "across the seven in-scope objects X ranges A to B"; this script is
where A and B come from.

Covers:
  K1  ClassF1 == always-reject, exact-match count and the exception
  K3  achieved/nominal false-positive area ratio, per rule, per q, spanned over objects,
      reported both over all conditions and over `regular` alone
  K5  ECE spread across conditions, per rule, per object, plus absolute ECE
  decoupling  Spearman(AucPro, SegF1) across objects

    python scripts/object_axis.py
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "src"))
import utf8_stdout  # noqa: F401,E402  console is cp1254 here; see src/utf8_stdout.py
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"

# D-046. Ordered by best-over-rules AucPro.
IN_SCOPE = ["vial", "fabric", "sheet_metal", "walnuts", "rice", "fruit_jelly", "wallplugs"]
RULES = ["B0_raw", "B1_per_image_z", "B2_quantile_map", "C2_robust_conformal"]

def spearman(a, b):
    """Rank correlation, average ranks for ties. Kept local: one call, no scipy dependency."""
    def rank(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2 + 1
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r
    ra, rb = rank(a), rank(b)
    n = len(a)
    ma, mb = sum(ra) / n, sum(rb) / n
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    da = sum((x - ma) ** 2 for x in ra) ** 0.5
    db = sum((y - mb) ** 2 for y in rb) ** 0.5
    return num / (da * db)

def main():
    data = {o: json.loads((RES / f"shootout_{o}_L3.json").read_text()) for o in IN_SCOPE}

    # ---------------------------------------------------------------- K1
    k1 = []
    for o in IN_SCOPE:
        b = data[o]["rules"]["B0_raw"]["rows"]["regular"]
        k1.append({"object": o, "ClassF1": b["ClassF1"],
                   "always_reject": b["ClassF1_always_reject"],
                   "exact": abs(b["ClassF1"] - b["ClassF1_always_reject"]) < 5e-4,
                   "above_trivial": b["ClassF1"] > b["ClassF1_always_reject"]})

    # ---------------------------------------------------------------- K3
    k3 = {}
    for rn in RULES:
        per_q = {}
        for o in IN_SCOPE:
            cov = data[o]["rules"].get(rn, {}).get("coverage")
            if not cov:
                continue
            for q in cov:
                d = per_q.setdefault(q, {"all": [], "regular": [], "objects": []})
                ratios = [cov[q][c]["ratio_to_nominal"] for c in cov[q]]
                d["all"] += ratios
                d["regular"].append(cov[q]["regular"]["ratio_to_nominal"])
                d["objects"].append({"object": o, "min": min(ratios), "max": max(ratios),
                                     "regular": cov[q]["regular"]["ratio_to_nominal"]})
        k3[rn] = {
            q: {
                "n_objects": len(v["objects"]),
                "span_all_conditions": [min(v["all"]), max(v["all"])],
                "span_regular_only": [min(v["regular"]), max(v["regular"])],
                "n_objects_reaching_nominal_in_regular":
                    sum(1 for x in v["regular"] if x >= 1.0),
                "per_object": v["objects"],
            }
            for q, v in sorted(per_q.items(), key=lambda kv: float(kv[0]))
        }

    # ---------------------------------------------------------------- K5
    k5 = {}
    for rn in RULES:
        rows = []
        for o in IN_SCOPE:
            r = data[o]["rules"].get(rn)
            if not r:
                continue
            e = [r["rows"][c]["ECE"] for c in data[o]["conditions"]]
            rows.append({"object": o, "ECE_regular": r["rows"]["regular"]["ECE"],
                         "ECE_spread": max(e) - min(e)})
        k5[rn] = {
            "per_object": rows,
            "spread_span": [min(r["ECE_spread"] for r in rows),
                            max(r["ECE_spread"] for r in rows)],
            "absolute_ECE_span": [min(r["ECE_regular"] for r in rows),
                                  max(r["ECE_regular"] for r in rows)],
        }
    k5["B1_worse_than_B0_on"] = [
        r["object"] for r in k5["B1_per_image_z"]["per_object"]
        if r["ECE_regular"] > dict((x["object"], x["ECE_regular"])
                                   for x in k5["B0_raw"]["per_object"])[r["object"]]
    ]

    # ---------------------------------------------------------------- decoupling
    auc = [data[o]["rules"]["B0_raw"]["rows"]["regular"]["AucPro_0.05"] for o in IN_SCOPE]
    seg = [data[o]["rules"]["B0_raw"]["rows"]["regular"]["SegF1_micro"] for o in IN_SCOPE]
    board = json.loads((RES / "leaderboard_snapshot_2026-07-25.json").read_text())
    nd = [e for e in board
          if e["AucPro"]["avgScore"] > 0 and e["SegF1"]["avgScore"] > 0]
    dec = {
        "our_objects": {"n": len(IN_SCOPE),
                        "spearman_AucPro_SegF1": spearman(auc, seg)},
        "leaderboard_submissions": {
            "n_all": len(board),
            "spearman_AucPro_SegF1_all": spearman(
                [e["AucPro"]["avgScore"] for e in board],
                [e["SegF1"]["avgScore"] for e in board]),
            # Same pool as notes/leaderboard_intel.md: entries scoring exactly zero on
            # either metric are failed submissions, not measurements.
            "n_nondegenerate": len(nd),
            "spearman_AucPro_SegF1_nondegenerate": spearman(
                [e["AucPro"]["avgScore"] for e in nd],
                [e["SegF1"]["avgScore"] for e in nd]),
        },
        "largest_conversion_loss": sorted(
            ({"object": o, "AucPro": a, "SegF1": s, "loss": a - s}
             for o, a, s in zip(IN_SCOPE, auc, seg)),
            key=lambda r: -r["loss"])[:3],
    }

    payload = {"scope": IN_SCOPE, "scope_decision": "D-046, 7/8; `can` excluded",
               "resolution": "native per object",
               "K1_always_reject": k1, "K3_coverage": k3, "K5_ece": k5,
               "decoupling": dec}
    dest = RES / "object_axis.json"
    dest.write_text(json.dumps(payload, indent=2))

    ex = [r["object"] for r in k1 if not r["exact"]]
    print(f"K1  exact matches: {sum(r['exact'] for r in k1)}/{len(k1)} in scope; "
          f"exception {ex}, above trivial: {[r['above_trivial'] for r in k1 if not r['exact']]}")
    for rn in ("B0_raw", "B1_per_image_z", "B2_quantile_map"):
        q = "0.001"
        v = k3[rn][q]
        print(f"K3  {rn:22s} q=0.1%  all {v['span_all_conditions'][0]:8.2f}-"
              f"{v['span_all_conditions'][1]:8.2f}   regular "
              f"{v['span_regular_only'][0]:.2f}-{v['span_regular_only'][1]:.2f}   "
              f"reaching nominal in regular: "
              f"{v['n_objects_reaching_nominal_in_regular']}/{v['n_objects']}")
    for rn in ("B0_raw", "B1_per_image_z"):
        print(f"K5  {rn:22s} spread {k5[rn]['spread_span'][0]:.2e}-"
              f"{k5[rn]['spread_span'][1]:.2e}  abs ECE "
              f"{k5[rn]['absolute_ECE_span'][0]:.3f}-{k5[rn]['absolute_ECE_span'][1]:.3f}")
    print(f"K5  B1 absolute ECE worse than B0 on: {k5['B1_worse_than_B0_on']}")
    lb = dec["leaderboard_submissions"]
    print(f"dec Spearman ours {dec['our_objects']['spearman_AucPro_SegF1']:.3f} "
          f"(n={dec['our_objects']['n']})  vs board "
          f"{lb['spearman_AucPro_SegF1_nondegenerate']:.3f} "
          f"(n={lb['n_nondegenerate']} non-degenerate; "
          f"{lb['spearman_AucPro_SegF1_all']:.3f} over all {lb['n_all']})")
    print(f"wrote {dest.relative_to(ROOT)}")

if __name__ == "__main__":
    main()
