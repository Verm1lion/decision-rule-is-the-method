"""Plot the Faz 1 result: map quality vs decision quality across illumination conditions.

    python scripts/plot_lighting_axis.py results/lighting_axis_vial.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

# Ordered by what the condition actually does, not alphabetically. shift_1..4 move the light
# geometrically and barely change global intensity; over/underexposure are photometric.
ORDER = ["regular", "shift_1", "shift_2", "shift_3", "shift_4", "overexposed", "underexposed"]
SHORT = {"regular": "regular", "shift_1": "shift 1", "shift_2": "shift 2",
         "shift_3": "shift 3", "shift_4": "shift 4",
         "overexposed": "overexp.", "underexposed": "underexp."}


def main(path):
    d = json.loads(Path(path).read_text())
    obj = d["object"]
    rows = {r["condition"]: r for r in d["rows"]}
    conds = [c for c in ORDER if c in rows] + [c for c in rows if c not in ORDER]
    x = range(len(conds))

    base = rows["regular"]
    # Print-size discipline (Q1-GATE 4.7): the figure is included at \linewidth, so its
    # native width must MATCH the ~6.5in single-column text width -- at 11.0in the
    # 7-9pt fonts printed at ~4pt. Fonts below are therefore true print sizes.
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.6), dpi=200)

    geo_end = sum(1 for c in conds if c.startswith("shift") or c == "regular") - 0.5

    # ---- panel 1: relative degradation, the C3 claim
    ax = axes[0]
    auc = [(rows[c]["AucPro_0.05"] / base["AucPro_0.05"] - 1) * 100 for c in conds]
    seg = [(rows[c]["SegF1_micro"] / base["SegF1_micro"] - 1) * 100 for c in conds]
    ax.axvspan(-0.5, geo_end, color="#94D82D", alpha=0.10)
    ax.axvspan(geo_end, len(conds) - 0.5, color="#FF922B", alpha=0.12)
    ax.axhline(0, color="#adb5bd", lw=0.8)
    ax.plot(x, auc, "o-", color="#4C6EF5", lw=1.6, ms=5, label="AucPro$_{0.05}$ (map)")
    ax.plot(x, seg, "s-", color="#D55E00", lw=1.6, ms=5, label="SegF1 (decision)")
    ax.set_ylabel("change vs regular (%)", fontsize=9)
    # D-021: no hand-typed scalar, in the figure either. Panel titles are derived from the
    # same rows the panels plot, so a changed measurement changes the title with it.
    ax.set_title(f"worst: SegF1 $-${abs(min(seg)):.1f}%, "
                 f"AucPro $-${abs(min(auc)):.1f}%", fontsize=8)
    ax.legend(fontsize=7, loc="lower left")
    ax.text(geo_end / 2 - 0.5, ax.get_ylim()[1] * 0.86, "geometric", fontsize=7,
            ha="center", color="#5C940D")
    ax.text((geo_end + len(conds) - 0.5) / 2, ax.get_ylim()[1] * 0.86, "photometric",
            fontsize=7, ha="center", color="#B35309")

    # ---- panel 2: ECE
    ax = axes[1]
    ece = [rows[c]["ECE"] for c in conds]
    colors = ["#4C6EF5" if c == "regular" else
              "#94D82D" if c.startswith("shift") else "#FF922B" for c in conds]
    ax.bar(x, ece, color=colors, width=0.66)
    ax.axhline(base["ECE"], color="#4C6EF5", ls="--", lw=0.9)
    ax.set_ylabel("ECE (15 equal-width bins)", fontsize=9)
    ax.set_title(f"ECE up to ${max(ece) / base['ECE']:.1f}\\times$ the "
                 "training value", fontsize=8)

    # ---- panel 3: predicted-positive rate at the FIXED threshold
    ax = axes[2]
    pos = [rows[c]["pred_positive_rate"] * 100 for c in conds]
    ax.bar(x, pos, color=colors, width=0.66)
    ax.axhline(base["pred_positive_rate"] * 100, color="#4C6EF5", ls="--", lw=0.9)
    ax.set_ylabel("pixels flagged anomalous (%)", fontsize=9)
    ax.set_title(f"$\\mu+3\\sigma$ fires up to "
                 f"${max(pos) / (base['pred_positive_rate'] * 100):.1f}\\times$ "
                 "as often", fontsize=8)

    for ax in axes:
        ax.set_xticks(list(x))
        ax.set_xticklabels([SHORT.get(c, c) for c in conds], fontsize=7,
                           rotation=40, ha="right")
        ax.tick_params(labelsize=8)
        ax.grid(axis="y", alpha=0.18, lw=0.5)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

    fig.suptitle(
        f"{obj}: threshold calibrated once on regular-only defect-free validation, then held fixed",
        fontsize=9.5, y=1.02)
    fig.tight_layout()
    out = ROOT / "paper" / "figures" / f"fig_lighting_axis_{obj}"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), bbox_inches="tight")
    print(f"wrote {out}.pdf / .png")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/lighting_axis_vial.json")
