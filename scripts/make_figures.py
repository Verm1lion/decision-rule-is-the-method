"""Generate the FAZ 5 figures in paper/figures/ from the result artefacts.

Sibling of make_tables.py, same discipline (D-021, D-030): no data point is typed by
hand -- every marker is read from a JSON artefact under results/. Each figure replaces
a body table that moves to Appendix A (notes/faz5_analysis.json records the mapping):

  fig_seed_band          <- results/ws4_verdict.json            (replaces tab_ws4)
  fig_coverage_nominal   <- results/object_axis.json            (replaces tab_coverage)
  fig_drift_illumination <- results/shootout_<obj>_L3.json      (replaces tab_drift)
  fig_pairwise_forest    <- results/shootout_<obj>_L3.json      (replaces tab_pairwise)
  fig_k6_plateau         <- results/ws1/shootout_*_native_*.json (replaces tab_k6)

    python scripts/make_figures.py            # all five
    python scripts/make_figures.py seed_band  # one
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import utf8_stdout  # noqa: F401,E402  console is cp1254 here

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
FIGS = ROOT / "paper" / "figures"

# Same object order as make_tables.py (best-over-rules AucPro).
IN_SCOPE = ["vial", "fabric", "sheet_metal", "walnuts", "rice", "fruit_jelly", "wallplugs"]
RULES = ["B0_raw", "B1_per_image_z", "B2_quantile_map", "C2_robust_conformal"]
RULE_SHORT = {"B0_raw": "B0", "B1_per_image_z": "B1",
              "B2_quantile_map": "B2", "C2_robust_conformal": "C2"}
# Palette (audit E7): the four rule colours are the Okabe-Ito colour-blind-safe set,
# because the audit flagged the old B0-red / B2-green pair as a deuteranopia risk.
# Semantics kept: B0 warm (vermillion), B1 blue, B2 cool green, C2 orange.
COLOR = {"B0_raw": "#D55E00", "B1_per_image_z": "#0072B2",
         "B2_quantile_map": "#009E73", "C2_robust_conformal": "#E69F00"}
BAND = dict(color="#74B816", alpha=0.15, lw=0)  # +-10% nominal band shading


def load_l3(obj):
    p = RES / f"shootout_{obj}_L3.json"
    return json.loads(p.read_text()) if p.exists() else None


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(alpha=0.18, lw=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=7)


def save(fig, stem):
    FIGS.mkdir(parents=True, exist_ok=True)
    out = FIGS / f"{stem}.pdf"
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out} / .png")


# ------------------------------------------------------------------ WS-4 seed band
def fig_seed_band():
    """Seeds 42-46: K4 margins stay above the pre-registered 2x bar; B2 drifts least."""
    d = json.loads((RES / "ws4_verdict.json").read_text())["per_object"]
    objs = list(d.keys())  # vial, sheet_metal
    fig, axes = plt.subplots(2, len(objs), figsize=(6.6, 3.9), dpi=200, sharex=True)

    for j, o in enumerate(objs):
        seeds = sorted(d[o]["per_seed"], key=int)
        x = [int(s) for s in seeds]
        top, bot = axes[0][j], axes[1][j]

        ymax = 0.0
        for key, color, label in (("B1_over_B2", "#0072B2", "B1 drift / B2 drift"),
                                  ("C2_over_B2", "#E69F00", "C2 drift / B2 drift")):
            y = [d[o]["per_seed"][s]["k4_ratios"][key] for s in seeds]
            ymax = max(ymax, max(y))
            top.plot(x, y, "o-", lw=1.3, ms=4, color=color)
            top.annotate(label, (x[-1], y[-1]), textcoords="offset points",
                         xytext=(-2, 6), ha="right", fontsize=7, color=color)
            print(f"  seed_band {o} {key}: " +
                  " ".join(f"{s}:{v:.3f}" for s, v in zip(seeds, y)))
        top.axhline(2.0, color="#868E96", lw=0.9, ls="--")
        top.annotate("pre-registered 2$\\times$ bar", (x[0], 2.0),
                     textcoords="offset points", xytext=(2, -9),
                     fontsize=7, color="#868E96")
        top.set_ylim(0, ymax * 1.22)  # data-driven: the two objects' margins differ in scale
        top.set_title(o, fontsize=8)
        if j == 0:
            top.set_ylabel("K4 margin", fontsize=7.5)

        for rn in ("B0", "B1", "B2", "C2"):
            y = [d[o]["per_seed"][s]["drift"][rn] for s in seeds]
            full = {"B0": "B0_raw", "B1": "B1_per_image_z",
                    "B2": "B2_quantile_map", "C2": "C2_robust_conformal"}[rn]
            bot.plot(x, y, "s-", lw=1.1, ms=3.4, color=COLOR[full])
            bot.annotate(rn, (x[-1], y[-1]), textcoords="offset points",
                         xytext=(4, -2), fontsize=7, color=COLOR[full])
        bot.set_yscale("log")
        bot.set_xticks(x)
        bot.set_xticklabels([("\\textbf{42}" if plt.rcParams["text.usetex"] else "42")
                             if s == 42 else str(s) for s in x])
        bot.set_xlabel("seed (42 = used throughout the paper)", fontsize=7.5)
        if j == 0:
            bot.set_ylabel("coverage drift", fontsize=7.5)

        for ax in (top, bot):
            style(ax)
    fig.tight_layout()
    save(fig, "fig_seed_band")


# ------------------------------------------------------------- K3 coverage vs nominal
def fig_coverage_nominal():
    """Achieved/nominal FP-area ratio, all 7 objects x 4 rules at q=0.1%, native."""
    k3 = json.loads((RES / "object_axis.json").read_text())["K3_coverage"]
    q = "0.001"
    FLOOR = 1e-4  # display floor; exact zeros are drawn AT the floor as open triangles

    fig, ax = plt.subplots(figsize=(6.6, 3.0), dpi=200)
    ax.axhspan(0.9, 1.1, **BAND)
    ax.axhline(1.0, color="#74B816", lw=0.8, zorder=1)

    width = 0.19
    for r_i, rn in enumerate(RULES):
        per = {e["object"]: e for e in k3[rn][q]["per_object"]}
        xs, regs, lows, highs = [], [], [], []
        reg_zero, min_zero = [], []
        for o_i, o in enumerate(IN_SCOPE):
            if o not in per:
                continue
            e = per[o]
            xpos = o_i + (r_i - 1.5) * width
            lo, hi, reg = e["min"], e["max"], e["regular"]
            i = len(xs)
            if reg <= 0:
                reg_zero.append(i)   # regular itself achieved exactly zero
            if lo <= 0:
                min_zero.append(i)   # some condition achieved exactly zero
            xs.append(xpos)
            regs.append(max(reg, FLOOR))
            lows.append(max(lo, FLOOR))
            highs.append(max(hi, FLOOR))
            print(f"  coverage {rn:22s} {o:12s} min={lo:10.4g} reg={reg:10.4g} max={hi:10.4g}")
        ax.vlines(xs, lows, highs, color=COLOR[rn], lw=1.4, alpha=0.85)
        solid = [i for i in range(len(xs)) if i not in reg_zero]
        ax.plot([xs[i] for i in solid], [regs[i] for i in solid],
                "o", ms=3.6, color=COLOR[rn], label=RULE_SHORT[rn])
        if reg_zero:  # regular = 0: open dot AT the floor
            ax.plot([xs[i] for i in reg_zero], [FLOOR] * len(reg_zero),
                    "o", ms=3.6, mfc="none", color=COLOR[rn],
                    label=RULE_SHORT[rn] if not solid else None)
        if min_zero:  # whisker bottom is a floored zero: open triangle at the floor
            ax.plot([xs[i] for i in min_zero], [FLOOR] * len(min_zero),
                    "v", ms=3.4, mfc="none", color=COLOR[rn])

    ax.set_yscale("log")
    ax.set_ylim(FLOOR * 0.6, 2e3)
    ax.set_xticks(range(len(IN_SCOPE)))
    ax.set_xticklabels([o.replace("_", "\n") for o in IN_SCOPE], fontsize=7)
    ax.set_ylabel("achieved / nominal FP-area ratio", fontsize=8)
    ax.annotate("$\\pm10\\%$ band", (len(IN_SCOPE) - 0.55, 1.0),
                fontsize=7, color="#5C940D", va="center")
    ax.legend(fontsize=7, ncol=4, frameon=False, loc="upper right",
              handletextpad=0.2, columnspacing=0.9)
    style(ax)
    fig.tight_layout()
    save(fig, "fig_coverage_nominal")


# --------------------------------------------------------- K4 drift across illumination
def fig_drift_illumination():
    """Per-condition achieved/nominal trajectories, 7 small multiples, q=0.1%."""
    FLOOR = 1e-3  # display floor; exact zeros drawn as open triangles at the floor
    fig, axes = plt.subplots(2, 4, figsize=(6.6, 3.4), dpi=200, sharey=True)
    axes = axes.ravel()
    n_floor = 0

    for i, o in enumerate(IN_SCOPE):
        ax, d = axes[i], load_l3(o)
        conds = d["conditions"]
        # photometric block first, then geometric shifts
        order = ([c for c in conds if "exposed" in c or c == "regular"]
                 + [c for c in conds if c.startswith("shift")])
        order.sort(key=lambda c: {"underexposed": 0, "regular": 1, "overexposed": 2}
                   .get(c, 3 + int(c.split("_")[-1]) if c.startswith("shift") else 9))
        x = range(len(order))
        ax.axhspan(0.9, 1.1, **BAND)
        for rn in RULES:
            cov = d["rules"].get(rn, {}).get("coverage", {}).get("0.001")
            if not cov:
                continue
            raw = [cov[c]["ratio_to_nominal"] for c in order]
            n_floor += sum(1 for v in raw if v <= 0)
            y = [max(v, FLOOR) for v in raw]
            ax.plot(x, y, "-", lw=1.0, ms=2.6, color=COLOR[rn],
                    marker="o", markevery=[k for k, v in enumerate(raw) if v > 0])
            zero_ix = [k for k, v in enumerate(raw) if v <= 0]
            if zero_ix:
                ax.plot([list(x)[k] for k in zero_ix], [FLOOR] * len(zero_ix),
                        "v", ms=3.2, mfc="none", color=COLOR[rn])
        ax.set_yscale("log")
        ax.set_title(o, fontsize=7.5)
        abbrev = {"underexposed": "ue", "regular": "reg", "overexposed": "oe"}
        ax.set_xticks(list(x))
        ax.set_xticklabels([abbrev.get(c, "s" + c.split("_")[-1]) for c in order],
                           fontsize=7)
        style(ax)
    # legend panel in the unused 8th slot
    axL = axes[len(IN_SCOPE)]
    axL.axis("off")
    for rn in RULES:
        axL.plot([], [], "o-", color=COLOR[rn], label=RULE_SHORT[rn], lw=1.2, ms=3)
    axL.plot([], [], "v", mfc="none", color="#495057", label="achieved rate $=0$")
    axL.legend(fontsize=7.5, loc="center", frameon=False)
    axes[0].set_ylabel("achieved / nominal", fontsize=7.5)
    axes[4].set_ylabel("achieved / nominal", fontsize=7.5)
    print(f"  drift_illumination: {n_floor} exact-zero points drawn at the display floor")
    fig.tight_layout()
    save(fig, "fig_drift_illumination")


# ------------------------------------------------------------ K0 paired-bootstrap forest
def fig_pairwise_forest():
    """Forest plot of Delta = SegF1(B0) - SegF1(rule), both axes, 95% scene bootstrap."""
    rules = ["B1_per_image_z", "B2_quantile_map", "C2_robust_conformal"]
    fig, ax = plt.subplots(figsize=(6.6, 4.6), dpi=200)
    ytick, ylab = [], []
    y = 0
    n_sig = 0
    for o in IN_SCOPE:
        d = load_l3(o)
        for rn in rules:
            row_y = y
            ytick.append(row_y)
            ylab.append(f"{o}  {RULE_SHORT[rn]}")
            for axis, dy, filled in (("regular", +0.16, False), ("mixture", -0.16, True)):
                v = (d.get("cross_rule_regular", {}).get(rn, {}).get("SegF1_micro")
                     if axis == "regular" else d.get("cross_rule_mixture", {}).get(rn))
                if not v:
                    continue
                sig = v["excludes_zero"]
                n_sig += sig
                color = COLOR[rn] if sig else "#ADB5BD"
                ax.plot([v["lo"], v["hi"]], [row_y + dy] * 2, "-", lw=1.3, color=color)
                ax.plot(v["point"], row_y + dy, "o", ms=3.6, color=color,
                        mfc=color if filled else "white", mew=1.1)
                print(f"  forest {o:12s} {RULE_SHORT[rn]} {axis:8s} "
                      f"{v['point']:+.3f} [{v['lo']:+.3f},{v['hi']:+.3f}]"
                      f"{'  *' if sig else ''}")
            y -= 1
        y -= 0.7  # gap between objects
    ax.axvline(0, color="#495057", lw=0.9)
    ax.set_yticks(ytick)
    ax.set_yticklabels(ylab, fontsize=7)
    ax.set_xlabel("$\\Delta$ = SegF1(B0) $-$ SegF1(rule); negative = rule beats baseline",
                  fontsize=8)
    ax.plot([], [], "o", color="#495057", mfc="white", mew=1.1, label="regular axis")
    ax.plot([], [], "o", color="#495057", label="mixture axis")
    ax.plot([], [], "o-", color="#ADB5BD", label="interval crosses zero")
    ax.legend(fontsize=7, frameon=False, loc="lower left")
    style(ax)
    print(f"  forest: {n_sig} intervals exclude zero")
    fig.tight_layout()
    save(fig, "fig_pairwise_forest")


# ----------------------------------------------------------------- K6 plateau offsets
def fig_k6_plateau():
    """B2's ratio band per carrier-object pair: narrow bars at pair-dependent heights."""
    pairs = [(c, o) for c in ("padim", "patchcore_wrn50")
             for o in ("vial", "sheet_metal", "wallplugs")]
    fig, ax = plt.subplots(figsize=(6.6, 2.1), dpi=200)
    ax.axvspan(0.9, 1.1, **BAND)
    ax.axvline(1.0, color="#74B816", lw=0.8, zorder=1)
    ylab = []
    for i, (car, o) in enumerate(pairs):
        p = RES / "ws1" / f"shootout_{o}_native_{car}.json"
        d = json.loads(p.read_text())
        cov = d["rules"]["B2_quantile_map"]["coverage"]["0.001"]
        v = [cov[c]["ratio_to_nominal"] for c in d["conditions"]]
        lo, hi = min(v), max(v)
        reg = cov["regular"]["ratio_to_nominal"]
        y = -i
        color = "#1971C2" if car == "padim" else "#7048E8"
        ax.plot([lo, hi], [y, y], "-", lw=2.4, color=color, alpha=0.75,
                solid_capstyle="round")
        ax.plot(reg, y, "o", ms=4, color=color, mfc="white", mew=1.2)
        ylab.append((y, f"{'PaDiM' if car == 'padim' else 'PatchCore'}  {o}"))
        print(f"  k6 {car:16s} {o:12s} min={lo:.3f} reg={reg:.3f} max={hi:.3f} "
              f"spread={hi - lo:.3f}")
    ax.set_xscale("log")
    ticks = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:g}" for t in ticks], fontsize=7)
    ax.minorticks_off()
    ax.set_yticks([y for y, _ in ylab])
    ax.set_yticklabels([t for _, t in ylab], fontsize=7)
    ax.set_xlabel("B2 achieved / nominal FP-area ratio at $q=0.1\\%$ (log scale)",
                  fontsize=7.5)
    ax.annotate("$\\pm10\\%$ band", (1.0, 0.55), fontsize=7, color="#5C940D",
                ha="center")
    ax.set_ylim(-len(pairs) + 0.4, 1.0)
    style(ax)
    fig.tight_layout()
    save(fig, "fig_k6_plateau")


def fig_dataset():
    """Benchmark overview (D-080; asked for by Kaya Kuru, 2026-08): the eight objects,
    one defect-free and one defective image each (mask overlaid), and one vial scene
    under four illumination conditions. Unlike every other figure here, the inputs are
    dataset images, not result artefacts: nothing is measured, so D-021 is not in play.
    Selection is deterministic: the first sorted scene whose regular-condition mask is
    non-empty. Thumbnails are downscaled to 256 px so the shipped PDF stays small."""
    import numpy as np
    from PIL import Image

    DATA = ROOT / "data"
    OBJECTS = ["vial", "fabric", "sheet_metal", "walnuts", "rice", "fruit_jelly",
               "wallplugs", "can"]  # in-scope order, then the out-of-scope eighth
    THUMB = 256
    VERMILION = "#D55E00"  # Okabe-Ito, same as B0 elsewhere (D-072 palette)

    def pad_square(im, resample, fill="white"):
        """Thumbnail, then centre on a square canvas so every tile shares one
        aspect: mixed portrait/landscape/strip objects would otherwise stagger the
        grid. Images pad with white; masks MUST pad with black, or the padding
        itself reads as defect when thresholded."""
        im.thumbnail((THUMB, THUMB), resample)
        canvas = Image.new("RGB", (THUMB, THUMB), fill)
        ox, oy = (THUMB - im.width) // 2, (THUMB - im.height) // 2
        canvas.paste(im.convert("RGB"), (ox, oy))
        return np.asarray(canvas), (ox, oy)

    def load(path):
        return pad_square(Image.open(path), Image.LANCZOS)[0]

    def first_defect(obj):
        bad = DATA / obj / "test_public" / "bad"
        gts = DATA / obj / "test_public" / "ground_truth" / "bad"
        for img in sorted(bad.glob("*_regular.png")):
            mask = gts / f"{img.stem}_mask.png"
            if mask.exists():
                arr = np.asarray(Image.open(mask).convert("L"))
                if arr.max() > 0:
                    return img, mask
        raise FileNotFoundError(f"no defective regular scene with a mask for {obj}")

    fig = plt.figure(figsize=(6.5, 3.9), dpi=200)
    gs = fig.add_gridspec(3, 8, height_ratios=[1.0, 1.0, 1.15],
                          hspace=0.16, wspace=0.06)

    for j, obj in enumerate(OBJECTS):
        ax = fig.add_subplot(gs[0, j])
        good = sorted((DATA / obj / "train" / "good").glob("*_regular.png"))[0]
        ax.imshow(load(good))
        ax.set_title(obj.replace("_", " "), fontsize=7.5, pad=2)
        ax.set_axis_off()
        if j == 0:
            ax.text(-0.18, 0.5, "defect-free", transform=ax.transAxes, fontsize=7.5,
                    rotation=90, va="center", ha="center")

        ax = fig.add_subplot(gs[1, j])
        img, mask_path = first_defect(obj)
        arr = load(img)
        ax.imshow(arr)
        # pad the mask exactly as the image so the overlay lands on the defect
        mask, _ = pad_square(Image.open(mask_path).convert("L"), Image.NEAREST,
                             fill="black")
        hit = mask[..., 0] > 0
        overlay = np.zeros((*hit.shape, 4))
        overlay[hit] = matplotlib.colors.to_rgba(VERMILION, alpha=0.45)
        ax.imshow(overlay)
        # the median defect covers 0.14% of its image, so at tile scale the fill can
        # vanish: box the mask's extent, with a minimum box side so that even a
        # 16x6-pixel defect (can's smallest) stays locatable in print.
        ys, xs = np.nonzero(hit)
        cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
        w = max(xs.max() - xs.min() + 8, 18)
        h = max(ys.max() - ys.min() + 8, 18)
        ax.add_patch(plt.Rectangle((cx - w / 2, cy - h / 2), w, h,
                                   fill=False, edgecolor=VERMILION, linewidth=0.9))
        ax.set_axis_off()
        if j == 0:
            ax.text(-0.18, 0.5, "defective", transform=ax.transAxes, fontsize=7.5,
                    rotation=90, va="center", ha="center")

    # bottom: one vial scene under the training illumination and three of the
    # conditions test_public adds -- the axis the C3/K5 measurements walk.
    conds = ["regular", "shift_2", "underexposed", "overexposed"]
    scene = "000"
    for k, cond in enumerate(conds):
        ax = fig.add_subplot(gs[2, 2 * k:2 * k + 2])
        p = DATA / "vial" / "test_public" / "bad" / f"{scene}_{cond}.png"
        ax.imshow(load(p))
        ax.set_xlabel(cond.replace("_", " "), fontsize=7.5, labelpad=2)
        ax.set_xticks([]), ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        if k == 0:
            ax.text(-0.10, 0.5, "one scene,\nfour conditions", transform=ax.transAxes,
                    fontsize=7.5, rotation=90, va="center", ha="center")

    save(fig, "fig_dataset")


ALL = {"seed_band": fig_seed_band, "coverage_nominal": fig_coverage_nominal,
       "drift_illumination": fig_drift_illumination,
       "pairwise_forest": fig_pairwise_forest, "k6_plateau": fig_k6_plateau,
       "dataset": fig_dataset}

if __name__ == "__main__":
    wanted = sys.argv[1:] or list(ALL)
    for w in wanted:
        if w not in ALL:
            sys.exit(f"unknown figure: {w} (choose from {', '.join(ALL)})")
        print(f"[make_figures] {w}")
        ALL[w]()
