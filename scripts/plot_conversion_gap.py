"""Teaser figure: anomaly-map quality vs thresholded decision quality.

Every point is one MVTec AD 2 leaderboard entry. x = AucPro (threshold-free map quality),
y = SegF1 (thresholded, and the metric that actually decides rank). If thresholding were
solved, the cloud would hug a monotone curve; instead it fans out, and the fan is the
head-room this project targets.

    python scripts/plot_conversion_gap.py results/leaderboard_snapshot_<date>.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "paper" / "figures" / "fig_teaser.pdf"

# Callouts are DERIVED, not named and hand-labelled. An earlier version hard-coded the
# entry names and their scores, which drifted out of step with the text (it said the best
# map was "only rank 13" under a ranking the paper does not use). The two points worth
# calling out are the extremes of each axis, and what makes them worth calling out is each
# one's rank on the OTHER axis -- which is the paper's claim, so it must be computed.
def callouts(entries):
    """-> [(entry, label, dx, dy, ha)] for the best-SegF1 and best-AucPro entries."""
    by_seg = sorted(entries, key=lambda e: -e["SegF1"]["avgScore"])
    by_auc = sorted(entries, key=lambda e: -e["AucPro"]["avgScore"])
    seg_rank = {id(e): i + 1 for i, e in enumerate(by_seg)}
    auc_rank = {id(e): i + 1 for i, e in enumerate(by_auc)}
    n = len(entries)

    def ord_(k):
        suf = "th" if 11 <= k % 100 <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(k % 10, "th")
        return f"{k}{suf}"

    return [
        (by_seg[0],
         f"best decision on the board\n{ord_(auc_rank[id(by_seg[0])])} of {n} on AucPro",
         -10, 20, "right"),
        (by_auc[0],
         f"best anomaly maps on the board\n{ord_(seg_rank[id(by_auc[0])])} of {n} on SegF1",
         0, 30, "center"),
    ]


def main(path):
    entries = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    x = [e["AucPro"]["avgScore"] for e in entries]
    y = [e["SegF1"]["avgScore"] for e in entries]

    # 6.5 in = the elsarticle 3p \textwidth (468 pt), so the print scale is x1.00 and
    # this figure no longer blows up x1.30 relative to every other figure (audit E5).
    fig, ax = plt.subplots(figsize=(6.5, 5.2), dpi=200)

    ax.scatter(x, y, s=9, alpha=0.30, linewidths=0, color="#4C6EF5", label="leaderboard entry")

    # The AucPro >= 70 band: strong maps, wildly varying decisions.
    ax.axvspan(70, 100, color="#FF922B", alpha=0.08, zorder=0)
    strong = [(a, b) for a, b in zip(x, y) if a >= 70]
    if strong:
        loss = [a - b for a, b in strong]
        ax.text(
            71.0,
            3.0,
            f"AucPro $\\geq$ 70: n={len(strong)}\nmean conversion loss "
            f"{sum(loss)/len(loss):+.1f} F1",
            fontsize=7.5,
            color="#B35309",
            va="bottom",
        )

    # y = x is the "no loss at thresholding" reference.
    ax.plot([0, 100], [0, 100], ls="--", lw=0.9, color="#868E96", zorder=1,
            label="no conversion loss ($SegF1 = AucPro$)")

    # Degenerate submissions: SegF1 == 0 despite a valid map.
    dz = [(a, b) for a, b in zip(x, y) if b == 0.0 and a > 0]
    if dz:
        ax.scatter(*zip(*dz), s=22, marker="x", linewidths=0.9, color="#D55E00",
                   label=f"SegF1 $=0$ with valid map (n={len(dz)})")

    for e, label, dx, dy, ha in callouts(entries):
        ax.annotate(
            label,
            (e["AucPro"]["avgScore"], e["SegF1"]["avgScore"]),
            textcoords="offset points",
            xytext=(dx, dy),
            ha=ha,
            fontsize=7.5,
            color="#212529",
            arrowprops=dict(arrowstyle="-", lw=0.6, color="#212529",
                            shrinkA=0, shrinkB=4),
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85),
        )
        ax.scatter([e["AucPro"]["avgScore"]], [e["SegF1"]["avgScore"]],
                   s=30, facecolors="none", edgecolors="#212529", linewidths=0.9, zorder=3)
        print(f"  callout: {e['methodName']!r} AucPro {e['AucPro']['avgScore']:.1f} "
              f"SegF1 {e['SegF1']['avgScore']:.1f} -- {label.replace(chr(10), ' / ')}")

    # D-069 extended (audit G2): no em dashes in figure-internal text either.
    ax.set_xlabel("AucPro$_{0.05}$: map quality, threshold-free", fontsize=9)
    ax.set_ylabel("SegF1: decision quality, decides rank", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.18, lw=0.5)
    ax.set_axisbelow(True)
    ax.legend(fontsize=7.5, loc="upper left", framealpha=0.9)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT)
    fig.savefig(OUT.with_suffix(".png"))
    print(f"wrote {OUT} and {OUT.with_suffix('.png')}")
    print(f"n = {len(entries)} entries")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/leaderboard_snapshot.json")
