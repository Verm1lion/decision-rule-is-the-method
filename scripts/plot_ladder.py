"""K2 figure: rule conclusions reverse with resolution.

Two panels, one point per ladder level, all numbers read from the artefacts.

Left  -- the cost of photometric shift to each rule, as a percentage of its own SegF1 on the
         training illumination. The baseline's damage GROWS with resolution, so measuring at
         reduced scale understates the problem.
Right -- how much of that damage the per-image z-score recovers. It COLLAPSES with
         resolution: 93% at 1/16 area, 39% at native. This is the reversal K2 is about, and
         it is the reason a rule comparison run at 256x256 does not transfer.

The two panels move in opposite directions, which is the whole point and is hard to see in a
table.

    python scripts/plot_ladder.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import utf8_stdout  # noqa: F401,E402  console is cp1254 here

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "paper" / "figures" / "fig_ladder.pdf"
OBJ = "vial"


def main():
    levels = []
    for tag in ("_L1", "_L2", "_L3"):
        p = ROOT / "results" / f"shootout_{OBJ}{tag}.json"
        if p.exists():
            levels.append(json.loads(p.read_text()))
    levels.sort(key=lambda d: d["eval_mp"])
    if len(levels) < 2:
        sys.exit("need at least two ladder levels")

    mp, b0_pho, b1_pho, b0_geo, recov = [], [], [], [], []
    for d in levels:
        geo = [c for c in d["conditions"] if c.startswith("shift")]
        pho = [c for c in d["conditions"] if "exposed" in c]
        got = {}
        for rn in ("B0_raw", "B1_per_image_z"):
            r = d["rules"][rn]["rows"]
            reg = r["regular"]["SegF1_micro"]
            got[rn] = (
                (sum(r[c]["SegF1_micro"] for c in geo) / len(geo) / reg - 1) * 100,
                (sum(r[c]["SegF1_micro"] for c in pho) / len(pho) / reg - 1) * 100,
            )
        mp.append(d["eval_mp"])
        b0_geo.append(got["B0_raw"][0])
        b0_pho.append(got["B0_raw"][1])
        b1_pho.append(got["B1_per_image_z"][1])
        recov.append((1 - got["B1_per_image_z"][1] / got["B0_raw"][1]) * 100)

    fig, (axl, axr) = plt.subplots(1, 2, figsize=(6.6, 2.9), dpi=200)

    axl.plot(mp, b0_pho, "o-", lw=1.4, ms=5, color="#D55E00")
    axl.plot(mp, b1_pho, "s-", lw=1.4, ms=4.5, color="#0072B2")
    axl.plot(mp, b0_geo, "^--", lw=1.0, ms=4, color="#868E96")
    axl.axhline(0, color="#ADB5BD", lw=0.7, zorder=0)

    # Direct labels rather than a legend box: three lines, and any legend placement
    # collides with one of them.
    for series, colour, text, dy in (
        (b0_geo, "#868E96", "B0, geometric shift", 9),
        (b1_pho, "#0072B2", "B1 per-image $z$", 10),
        (b0_pho, "#D55E00", "B0 raw ($\\mu\\!+\\!3\\sigma$)", -14),
    ):
        axl.annotate(text, (mp[-1], series[-1]), textcoords="offset points",
                     xytext=(-6, dy), ha="right", fontsize=7.5, color=colour,
                     fontweight="medium")
    axl.set_xscale("log")
    axl.set_xticks(mp)
    axl.set_xticklabels([f"{m:.2f}" for m in mp])
    axl.set_xlabel("evaluation resolution (MP, log scale)", fontsize=8)
    axl.set_ylabel("$\\Delta$SegF1 vs training light (%)", fontsize=8)
    axl.set_title("cost of photometric shift grows", fontsize=8.5)
    axl.tick_params(labelsize=7.5)
    axl.grid(alpha=0.18, lw=0.5)
    axl.set_axisbelow(True)

    axr.plot(mp, recov, "D-", lw=1.5, ms=5, color="#009E73")
    for x, y in zip(mp, recov):
        axr.annotate(f"{y:.0f}%", (x, y), textcoords="offset points", xytext=(0, 8),
                     ha="center", fontsize=7)
    axr.axhline(0, color="#ADB5BD", lw=0.7, zorder=0)
    axr.set_xscale("log")
    axr.set_xticks(mp)
    axr.set_xticklabels([f"{m:.2f}" for m in mp])
    axr.set_ylim(0, 110)
    axr.set_xlabel("evaluation resolution (MP, log scale)", fontsize=8)
    axr.set_ylabel("of that damage recovered by B1 (%)", fontsize=8)
    axr.set_title("the cheap fix stops working", fontsize=8.5)
    axr.tick_params(labelsize=7.5)
    axr.grid(alpha=0.18, lw=0.5)
    axr.set_axisbelow(True)

    for ax in (axl, axr):
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight")
    fig.savefig(OUT.with_suffix(".png"), bbox_inches="tight")
    print(f"wrote {OUT} / .png")
    for m, a, b, r in zip(mp, b0_pho, b1_pho, recov):
        print(f"  {m:6.3f} MP   B0 {a:+6.1f}%   B1 {b:+6.1f}%   recovery {r:+5.1f}%")


if __name__ == "__main__":
    main()
