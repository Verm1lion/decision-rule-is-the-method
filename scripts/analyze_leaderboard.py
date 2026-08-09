"""Analyse a snapshot of the MVTec AD 2 leaderboard JSON.

The live endpoint is https://www.benchmark.mvtec.com/v1/leaderboard (public, no auth).
Official ranking, as implemented in the site's own JS bundle, is

    OverallRank = mean( Rank(SegF1.avgScore), Rank(SegF1Mixed.avgScore) )

i.e. AucPro and ClassF1 are *reported* but are not the ranking criterion.

Usage:
    python scripts/analyze_leaderboard.py results/leaderboard_snapshot_YYYY-MM-DD.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Alphabetical, as served by the API and shown on the site.
OBJECTS = [
    "can",
    "fabric",
    "fruit_jelly",
    "rice",
    "sheet_metal",
    "vial",
    "wallplugs",
    "walnuts",
]

METRICS = ["SegF1", "AucPro", "ClassF1", "SegF1Mixed", "AucProMixed", "ClassF1Mixed"]


def rank_by(entries, metric):
    """Competition ranking (1,2,2,4) on avgScore, descending. Mirrors the site's `ly()`."""
    ordered = sorted(entries, key=lambda e: e[metric]["avgScore"], reverse=True)
    ranks, rank, prev = {}, 1, None
    for i, e in enumerate(ordered):
        score = e[metric]["avgScore"]
        if prev is not None and score != prev:
            rank = i + 1
        prev = score
        ranks[id(e)] = rank
    return ranks


def overall_rank(entries):
    r_seg = rank_by(entries, "SegF1")
    r_mix = rank_by(entries, "SegF1Mixed")
    for e in entries:
        e["_RankSegF1"] = r_seg[id(e)]
        e["_RankSegF1Mixed"] = r_mix[id(e)]
        e["_MeanRank"] = (r_seg[id(e)] + r_mix[id(e)]) / 2
    return sorted(entries, key=lambda e: (e["_MeanRank"], -e["SegF1"]["avgScore"]))


def fmt_table(rows, headers):
    widths = [max(len(str(r[i])) for r in [headers] + rows) for i in range(len(headers))]
    line = "| " + " | ".join(str(h).ljust(widths[i]) for i, h in enumerate(headers)) + " |"
    sep = "|" + "|".join("-" * (w + 2) for w in widths) + "|"
    body = [
        "| " + " | ".join(str(r[i]).ljust(widths[i]) for i in range(len(headers))) + " |"
        for r in rows
    ]
    return "\n".join([line, sep] + body)


def main(path):
    entries = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    print(f"# leaderboard snapshot: {path}")
    print(f"total entries: {len(entries)}\n")

    ranked = overall_rank(entries)

    print("## Top 25 by official ranking (mean of SegF1 and SegF1Mixed ranks)\n")
    rows = []
    for i, e in enumerate(ranked[:25], 1):
        rows.append([
            i,
            e["methodName"][:34],
            f'{e["SegF1"]["avgScore"]:.2f}',
            f'{e["SegF1Mixed"]["avgScore"]:.2f}',
            f'{e["SegF1"]["avgScore"] - e["SegF1Mixed"]["avgScore"]:+.2f}',
            f'{e["AucPro"]["avgScore"]:.2f}',
            f'{e["AucProMixed"]["avgScore"]:.2f}',
            f'{e["ClassF1"]["avgScore"]:.2f}',
            f'{e["ClassF1Mixed"]["avgScore"]:.2f}',
            e["publicationTitle"][:28] or "-",
        ])
    print(fmt_table(rows, [
        "#", "method", "SegF1", "SegF1M", "dF1", "AucPro", "AucProM",
        "ClsF1", "ClsF1M", "publication",
    ]))

    print("\n## Best single value per metric (any entry)\n")
    rows = []
    for m in METRICS:
        best = max(entries, key=lambda e: e[m]["avgScore"])
        rows.append([m, f'{best[m]["avgScore"]:.2f}', best["methodName"][:38]])
    print(fmt_table(rows, ["metric", "best avg", "method"]))

    print("\n## Per-object ceiling: best score any method achieves, per object\n")
    rows = []
    for m in METRICS:
        cells = [m]
        for oi in range(len(OBJECTS)):
            cells.append(f'{max(e[m]["objScores"][oi] for e in entries):.1f}')
        rows.append(cells)
    print(fmt_table(rows, ["metric"] + [o[:9] for o in OBJECTS]))

    print("\n## Per-object scores of the current rank-1 method\n")
    top = ranked[0]
    print(f"method: {top['methodName']}  publication: {top['publicationTitle'] or '-'}\n")
    rows = []
    for m in METRICS:
        rows.append([m] + [f'{v:.1f}' for v in top[m]["objScores"]] + [f'{top[m]["avgScore"]:.2f}'])
    print(fmt_table(rows, ["metric"] + [o[:9] for o in OBJECTS] + ["avg"]))

    print("\n## Lighting-shift degradation among the top 25 (SegF1 - SegF1Mixed)\n")
    top25 = ranked[:25]
    deltas = [e["SegF1"]["avgScore"] - e["SegF1Mixed"]["avgScore"] for e in top25]
    print(f"mean delta   : {sum(deltas)/len(deltas):+.2f} F1 points")
    print(f"median delta : {sorted(deltas)[len(deltas)//2]:+.2f}")
    print(f"max drop     : {max(deltas):+.2f}  ({top25[deltas.index(max(deltas))]['methodName'][:40]})")
    print(f"min drop     : {min(deltas):+.2f}  ({top25[deltas.index(min(deltas))]['methodName'][:40]})")

    print("\n### per-object mean SegF1 -> SegF1Mixed drop over top 25\n")
    rows = []
    for oi, obj in enumerate(OBJECTS):
        a = sum(e["SegF1"]["objScores"][oi] for e in top25) / len(top25)
        b = sum(e["SegF1Mixed"]["objScores"][oi] for e in top25) / len(top25)
        rows.append([obj, f"{a:.1f}", f"{b:.1f}", f"{a-b:+.1f}"])
    print(fmt_table(rows, ["object", "SegF1", "SegF1Mixed", "drop"]))

    print("\n## AucPro vs SegF1 decoupling (the calibration headroom argument)\n")
    print("For each of the top 25: how good the anomaly MAP is (AucPro, threshold-free)")
    print("versus how good the BINARY decision is (SegF1, thresholded).\n")
    rows = []
    for i, e in enumerate(top25, 1):
        rows.append([
            i,
            e["methodName"][:30],
            f'{e["AucPro"]["avgScore"]:.1f}',
            f'{e["SegF1"]["avgScore"]:.1f}',
            f'{e["AucPro"]["avgScore"] - e["SegF1"]["avgScore"]:+.1f}',
            f'{e["AucProMixed"]["avgScore"]:.1f}',
            f'{e["SegF1Mixed"]["avgScore"]:.1f}',
            f'{e["AucProMixed"]["avgScore"] - e["SegF1Mixed"]["avgScore"]:+.1f}',
        ])
    print(fmt_table(rows, [
        "#", "method", "AucPro", "SegF1", "gap", "AucProM", "SegF1M", "gapM",
    ]))

    # Rank correlation between the threshold-free map quality and the thresholded score.
    def spearman(xs, ys):
        n = len(xs)
        rx = {v: i for i, v in enumerate(sorted(range(n), key=lambda k: xs[k]))}
        ry = {v: i for i, v in enumerate(sorted(range(n), key=lambda k: ys[k]))}
        d2 = sum((rx[i] - ry[i]) ** 2 for i in range(n))
        return 1 - 6 * d2 / (n * (n * n - 1))

    pool = [e for e in entries if e["AucPro"]["avgScore"] > 0 and e["SegF1"]["avgScore"] > 0]
    print(f"\nSpearman(AucPro, SegF1) over {len(pool)} entries      : "
          f'{spearman([e["AucPro"]["avgScore"] for e in pool], [e["SegF1"]["avgScore"] for e in pool]):.3f}')
    print(f'Spearman(AucProMixed, SegF1Mixed) over {len(pool)} entries: '
          f'{spearman([e["AucProMixed"]["avgScore"] for e in pool], [e["SegF1Mixed"]["avgScore"] for e in pool]):.3f}')

    print("\n## Entries carrying a publication title (named / citable methods), top 20 by ranking\n")
    named = [e for e in ranked if (e.get("publicationTitle") or "").strip()]
    rows = []
    for i, e in enumerate(named[:20], 1):
        rows.append([
            i,
            e["methodName"][:26],
            (e.get("publicationTitle") or "")[:44],
            f'{e["SegF1"]["avgScore"]:.2f}',
            f'{e["SegF1Mixed"]["avgScore"]:.2f}',
            f'{e.get("projectRuntime") or 0:.0f}' if e.get("projectRuntime") else "-",
            f'{e.get("projectMemory") or 0:.0f}' if e.get("projectMemory") else "-",
            (e.get("publicationUrl") or e.get("projectUrl") or "-")[:40],
        ])
    print(fmt_table(rows, ["#", "method", "publication", "SegF1", "SegF1M", "ms", "MB", "url"]))
    print(f"\n({len(named)} of {len(entries)} entries declare a publication title)")

    print("\n## Where the AucPro->SegF1 conversion loss is largest\n")
    print("Entries with a strong anomaly map (AucPro >= 70) sorted by how much SegF1 lags it.")
    print("This is head-room reachable WITHOUT touching the backbone.\n")
    strong = [e for e in entries if e["AucPro"]["avgScore"] >= 70]
    strong.sort(key=lambda e: e["AucPro"]["avgScore"] - e["SegF1"]["avgScore"], reverse=True)
    rows = []
    for e in strong[:15]:
        rows.append([
            e["methodName"][:34],
            f'{e["AucPro"]["avgScore"]:.1f}',
            f'{e["SegF1"]["avgScore"]:.1f}',
            f'{e["AucPro"]["avgScore"] - e["SegF1"]["avgScore"]:+.1f}',
            f'{e["ClassF1"]["avgScore"]:.1f}',
        ])
    print(fmt_table(rows, ["method", "AucPro", "SegF1", "conversion loss", "ClassF1"]))
    if strong:
        losses = [e["AucPro"]["avgScore"] - e["SegF1"]["avgScore"] for e in strong]
        print(f"\n{len(strong)} entries have AucPro >= 70; "
              f"mean conversion loss {sum(losses)/len(losses):+.1f} F1 points, max {max(losses):+.1f}")

    print("\n## Object difficulty ranking (mean over top-25 methods)\n")
    rows = []
    for oi, obj in enumerate(OBJECTS):
        seg = sum(e["SegF1"]["objScores"][oi] for e in top25) / len(top25)
        segm = sum(e["SegF1Mixed"]["objScores"][oi] for e in top25) / len(top25)
        auc = sum(e["AucPro"]["objScores"][oi] for e in top25) / len(top25)
        cls = sum(e["ClassF1"]["objScores"][oi] for e in top25) / len(top25)
        rows.append([obj, f"{seg:.1f}", f"{segm:.1f}", f"{auc:.1f}", f"{cls:.1f}", f"{auc-seg:+.1f}"])
    rows.sort(key=lambda r: float(r[1]))
    print(fmt_table(rows, ["object", "SegF1", "SegF1Mixed", "AucPro", "ClassF1", "conv.loss"]))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/leaderboard_snapshot.json")
