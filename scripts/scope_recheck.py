"""Re-check the 6/8 scope decision (D-043) against every rule, not just B0.

D-043 excluded `wallplugs` and `can` on the grounds that the carrier produces no usable
anomaly map. That judgement was made on B0's numbers alone. B0 is the RAW map, and AucPro
is pooled over a whole split, so a per-image transform genuinely changes it: B1/B2/C2 are
not monotone across images even though each is monotone within an image.

So "the carrier's map quality" is not a single number, and picking B0's is picking the
worst of five. This script recomputes the scope evidence as max-over-rules, which is the
statistic the scope question actually asks: is there ANY rule under which a thresholdable
map exists? If yes, the analysis of thresholding is defined on that object.

    python scripts/scope_recheck.py
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "src"))
import utf8_stdout  # noqa: F401,E402  console is cp1254 here; see src/utf8_stdout.py
import glob
import json
from pathlib import Path

# Leaderboard ceilings, per object, from results/leaderboard_snapshot_2026-07-25.json.
# objScores arrays are alphabetical (notes/leaderboard_intel.md line 70).
SNAPSHOT = "leaderboard_snapshot_2026-07-25.json"
ORDER = ["can", "fabric", "fruit_jelly", "rice", "sheet_metal", "vial", "wallplugs",
         "walnuts"]

ROOT = Path(__file__).resolve().parent.parent

def main():
    board = json.loads((ROOT / "results" / SNAPSHOT).read_text())
    ceil = {
        o: {
            "AucPro": max(e["AucPro"]["objScores"][i] for e in board) / 100.0,
            "SegF1": max(e["SegF1"]["objScores"][i] for e in board) / 100.0,
        }
        for i, o in enumerate(ORDER)
    }

    rows = []
    for f in sorted(glob.glob(str(ROOT / "results" / "shootout_*_L3.json"))):
        d = json.loads(Path(f).read_text())
        obj = d["object"]
        conds = d["conditions"]
        shifted = [c for c in conds if c != "regular"]
        per_rule = {}
        for rn, r in d["rules"].items():
            if rn.startswith("_"):
                continue
            reg = r["rows"]["regular"]
            mix = sum(r["rows"][c]["SegF1_micro"] for c in shifted) / len(shifted)
            per_rule[rn] = {
                "AucPro": reg["AucPro_0.05"],
                "SegF1_regular": reg["SegF1_micro"],
                "SegF1_shifted": mix,
                "proxy": 0.5 * reg["SegF1_micro"] + 0.5 * mix,
            }
        best_auc = max(per_rule.items(), key=lambda kv: kv[1]["AucPro"])
        best_seg = max(per_rule.items(), key=lambda kv: kv[1]["proxy"])
        b0 = per_rule["B0_raw"]
        rows.append({
            "object": obj,
            "eval_mp": d["eval_mp"],
            "B0_AucPro": b0["AucPro"],
            "B0_proxy": b0["proxy"],
            "best_AucPro": best_auc[1]["AucPro"],
            "best_AucPro_rule": best_auc[0],
            "best_proxy": best_seg[1]["proxy"],
            "best_proxy_rule": best_seg[0],
            "rule_headroom_proxy": best_seg[1]["proxy"] - b0["proxy"],
            "rule_headroom_ratio": (best_seg[1]["proxy"] / b0["proxy"]
                                    if b0["proxy"] > 1e-9 else float("inf")),
            "board_AucPro_ceiling": ceil[obj]["AucPro"],
            "board_SegF1_ceiling": ceil[obj]["SegF1"],
            "frac_of_board_AucPro_B0": b0["AucPro"] / ceil[obj]["AucPro"],
            "frac_of_board_AucPro_best": best_auc[1]["AucPro"] / ceil[obj]["AucPro"],
            "per_rule": per_rule,
        })
    rows.sort(key=lambda r: -r["best_AucPro"])

    hdr = (f"{'object':13s} {'B0 auc':>7} {'best auc':>9} {'rule':>10} "
           f"{'board':>7} {'%board':>7} | {'B0 proxy':>9} {'best proxy':>11} "
           f"{'rule':>10} {'x':>7}")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(f"{r['object']:13s} {r['B0_AucPro']:7.4f} {r['best_AucPro']:9.4f} "
              f"{r['best_AucPro_rule'].split('_')[0]:>10} "
              f"{r['board_AucPro_ceiling']:7.3f} "
              f"{r['frac_of_board_AucPro_best']*100:6.1f}% | "
              f"{r['B0_proxy']:9.4f} {r['best_proxy']:11.4f} "
              f"{r['best_proxy_rule'].split('_')[0]:>10} "
              f"{r['rule_headroom_ratio']:6.2f}x")

    dest = ROOT / "results" / "scope_recheck.json"
    dest.write_text(json.dumps({
        "question": ("Is the 6/8 scope of D-043 supported once map quality is measured "
                     "under every rule rather than under B0 alone?"),
        "statistic": ("max over rules, because the scope question is whether ANY rule "
                      "yields a thresholdable map"),
        "board_snapshot": SNAPSHOT,
        "objects": rows,
    }, indent=2))
    print(f"\nwrote {dest.relative_to(ROOT)}")

if __name__ == "__main__":
    main()
