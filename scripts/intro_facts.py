"""Every leaderboard number the Introduction quotes, generated rather than typed.

Two pools are reported everywhere, because they differ and the paper must say which it
uses:
  all            all 733 entries in the snapshot
  non-degenerate the 701 that score non-zero on both AucPro and SegF1; the 32 excluded
                 are failed submissions (valid AucPro, no usable binary map), not
                 measurements

    python scripts/intro_facts.py
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "src"))
import utf8_stdout  # noqa: F401,E402  console is cp1254 here; see src/utf8_stdout.py
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SNAPSHOT = "leaderboard_snapshot_2026-07-25.json"

def stats(pool, label):
    hi = [e for e in pool if e["AucPro"]["avgScore"] >= 70]
    drops = [e["AucPro"]["avgScore"] - e["SegF1"]["avgScore"] for e in hi]
    return {
        "pool": label,
        "n": len(pool),
        "n_AucPro_ge_70": len(hi),
        "mean_drop_AucPro_minus_SegF1": sum(drops) / len(drops) if drops else None,
        "max_drop": max(drops) if drops else None,
    }

def main():
    b = json.loads((ROOT / "results" / SNAPSHOT).read_text())
    nd = [e for e in b if e["AucPro"]["avgScore"] > 0 and e["SegF1"]["avgScore"] > 0]

    by_seg = sorted(b, key=lambda e: -e["SegF1"]["avgScore"])
    by_auc = sorted(b, key=lambda e: -e["AucPro"]["avgScore"])
    auc_rank = {id(e): i + 1 for i, e in enumerate(by_auc)}
    top = by_seg[0]

    payload = {
        "snapshot": SNAPSHOT,
        "snapshot_date": "2026-07-25",
        "gap_by_pool": [stats(b, "all"), stats(nd, "non-degenerate")],
        "best": {
            "SegF1_avg": max(e["SegF1"]["avgScore"] for e in b),
            "AucPro_avg": max(e["AucPro"]["avgScore"] for e in b),
        },
        "top_SegF1_entry": {
            "SegF1": top["SegF1"]["avgScore"],
            "SegF1Mixed": top["SegF1Mixed"]["avgScore"],
            "AucPro": top["AucPro"]["avgScore"],
            "rank_on_SegF1": 1,
            "rank_on_AucPro": auc_rank[id(top)],
            "n_entries": len(b),
        },
        "degenerate_submissions": {
            "n_SegF1_exactly_zero": sum(1 for e in b if e["SegF1"]["avgScore"] == 0),
            "n_SegF1_and_ClassF1_zero": sum(
                1 for e in b
                if e["SegF1"]["avgScore"] == 0 and e["ClassF1"]["avgScore"] == 0),
            "of_those_with_nonzero_AucPro": sum(
                1 for e in b
                if e["SegF1"]["avgScore"] == 0 and e["AucPro"]["avgScore"] > 0),
        },
        "illumination_cost_on_board": {
            "mean_SegF1_minus_SegF1Mixed": sum(
                e["SegF1"]["avgScore"] - e["SegF1Mixed"]["avgScore"] for e in nd) / len(nd),
            "pool": "non-degenerate",
        },
    }
    dest = ROOT / "results" / "intro_facts.json"
    dest.write_text(json.dumps(payload, indent=2))

    for s in payload["gap_by_pool"]:
        print(f"{s['pool']:16s} n={s['n']:4d}  AucPro>=70: {s['n_AucPro_ge_70']:3d}  "
              f"mean drop {s['mean_drop_AucPro_minus_SegF1']:.1f}  max {s['max_drop']:.1f}")
    t = payload["top_SegF1_entry"]
    print(f"top SegF1 entry: SegF1 {t['SegF1']:.1f} (rank 1), AucPro {t['AucPro']:.1f} "
          f"(rank {t['rank_on_AucPro']} of {t['n_entries']})")
    d = payload["degenerate_submissions"]
    print(f"SegF1 exactly 0: {d['n_SegF1_exactly_zero']}, of which "
          f"{d['of_those_with_nonzero_AucPro']} have a working AucPro")
    print(f"mean SegF1 - SegF1Mixed = "
          f"{payload['illumination_cost_on_board']['mean_SegF1_minus_SegF1Mixed']:.1f}")
    print(f"wrote {dest.relative_to(ROOT)}")

if __name__ == "__main__":
    main()
