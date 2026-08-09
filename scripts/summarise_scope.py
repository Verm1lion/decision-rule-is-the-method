"""Regenerate results/native_sweep_summary.json without a threshold constant.

The old file carried "gate": 0.4 — a number the auditor withdrew (D-038) and which would
invite exactly the question we cannot answer ("why 0.4?"). It is replaced by the sorted
carrier quality and the gaps between consecutive objects, so a reader can see the structure
and judge the scope decision themselves.

Reported honestly: the largest gap in the sequence IS the one separating the excluded
objects, but only by 1.13x over the next-largest gap. The scope decision therefore does NOT
rest on a clustering claim — it rests on the anomaly map being unusable, which is a
statement about the analysis being undefined rather than about a gap in a distribution.

    python scripts/summarise_scope.py
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "src"))
import utf8_stdout  # noqa: F401,E402  console is cp1254 here; see src/utf8_stdout.py
import glob
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent.parent
IN_SCOPE = {"vial", "fabric", "walnuts", "sheet_metal", "rice", "fruit_jelly", "wallplugs"}

def main():
    rows = []
    for f in sorted(glob.glob(str(ROOT / "results" / "shootout_*_L3.json"))):
        d = json.loads(Path(f).read_text())
        b = d["rules"]["B0_raw"]["rows"]["regular"]
        rows.append({
            "object": d["object"],
            "eval_mp": d["eval_mp"],
            "AucPro_0.05": b["AucPro_0.05"],
            "SegF1_micro": b["SegF1_micro"],
            "ClassF1": b["ClassF1"],
            "always_reject": b["ClassF1_always_reject"],
            "classf1_equals_always_reject": abs(b["ClassF1"] - b["ClassF1_always_reject"]) < 5e-4,
            "in_scope": d["object"] in IN_SCOPE,
        })
    rows.sort(key=lambda r: -r["AucPro_0.05"])

    gaps = [
        {"from": rows[i - 1]["object"], "to": rows[i]["object"],
         "gap": rows[i - 1]["AucPro_0.05"] - rows[i]["AucPro_0.05"]}
        for i in range(1, len(rows))
    ]
    ordered = sorted(gaps, key=lambda g: -g["gap"])
    med = median(g["gap"] for g in gaps)

    eq = sum(r["classf1_equals_always_reject"] for r in rows)
    eq_scope = sum(r["classf1_equals_always_reject"] for r in rows if r["in_scope"])
    n_scope = sum(r["in_scope"] for r in rows)

    payload = {
        "note": ("No numeric scope gate is applied; see notes/decisions.md D-038, D-043 and "
                 "D-046. Scope rests on the anomaly map being unusable on the excluded "
                 "object, not on a threshold or a clustering claim. The AucPro values in "
                 "this file are B0's; the scope decision itself is made on best-over-rules "
                 "AucPro against the leaderboard ceiling, in results/scope_recheck.json, "
                 "because B0 is one of the rules under test."),
        "resolution": "native per object",
        "objects": rows,
        "consecutive_gaps_in_AucPro": gaps,
        "gap_structure": {
            "largest": ordered[0],
            "second_largest": ordered[1],
            "largest_over_second": ordered[0]["gap"] / ordered[1]["gap"],
            "largest_over_median": ordered[0]["gap"] / med,
            "caveat": ("The largest gap does separate the excluded objects, but by only "
                       "1.13x over the next-largest gap, so these eight values are NOT "
                       "cleanly bimodal and no clustering argument should be made from them."),
        },
        "always_reject_identity": {
            "exact_matches_all_objects": f"{eq}/{len(rows)}",
            "exact_matches_in_scope": f"{eq_scope}/{n_scope}",
            "exception": [r["object"] for r in rows if not r["classf1_equals_always_reject"]],
            "note": ("The single exception sits BELOW the trivial always-reject score, i.e. "
                     "the decision rule fails to match even a degenerate classifier."),
        },
    }

    dest = ROOT / "results" / "native_sweep_summary.json"
    dest.write_text(json.dumps(payload, indent=2))
    print(f"wrote {dest.relative_to(ROOT)}")
    print(f"  ClassF1 == always-reject: {eq}/{len(rows)} overall, {eq_scope}/{n_scope} in scope")
    print(f"  exception: {payload['always_reject_identity']['exception']}")
    print(f"  largest AucPro gap {ordered[0]['gap']:.4f} "
          f"({ordered[0]['from']} -> {ordered[0]['to']}), "
          f"{payload['gap_structure']['largest_over_second']:.2f}x the next-largest "
          f"({ordered[1]['gap']:.4f})")

if __name__ == "__main__":
    main()
