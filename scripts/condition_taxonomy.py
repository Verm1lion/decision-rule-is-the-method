"""Derive the geometric/photometric condition taxonomy from measurement, on all eight objects.

A-1. `03_protocol.tex` says the distinction is "established by measurement rather than
assumed", and it is -- on `vial`, and then applied to the whole benchmark. The auditor checked
whether it transfers and it does not: on `wallplugs` the condition labelled \"geometric\"
(shift_2) moves mean intensity 3.5x further than the one labelled \"photometric\"
(underexposed). Label names and physical corruption are not the same thing here.

So this script stops trusting the names. For every object it measures each condition's mean
intensity against that object's own training images and assigns the regime from the number.
It then redoes the two-regime SegF1 comparison on all eight objects under both the
label-derived and the measurement-derived split, so the difference between them is visible
rather than asserted.

Intensity is the mean over all pixels and channels of the defect-free (`good`) test images of
a condition, in grey levels on 0--255. The train reference is the mean over the object's
training images. No model, no GPU -- this is arithmetic on pixels.

    python scripts/condition_taxonomy.py
"""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import utf8_stdout  # noqa: F401,E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RES = ROOT / "results"

OBJECTS = ["vial", "fabric", "sheet_metal", "walnuts", "rice", "fruit_jelly",
           "wallplugs", "can"]

# The split the paper currently uses, taken from the condition NAME.
LABEL_PHOTOMETRIC = {"overexposed", "underexposed"}

# Threshold on |mean intensity shift| in grey levels, above which a condition is
# photometric. Set from the vial measurement the paper already reports -- its geometric
# conditions move under 2 grey levels and its photometric ones move 7.5 and 22.4 -- so the
# gap is wide and anything in 3..7 gives the same answer on vial. Declared here rather than
# tuned: see the sensitivity sweep printed at the end.
PHOTOMETRIC_GREY_LEVELS = 5.0


def condition_of(p: Path) -> str:
    """`000_shift_2.png` -> `shift_2`, `013_regular.png` -> `regular`."""
    return re.sub(r"^\d+_", "", p.stem)


def mean_intensity(paths: list[Path]) -> float:
    """Mean grey level over EVERY image given, full resolution.

    No subsample. An earlier version capped this at 40 images, which silently truncated the
    train set -- `wallplugs` has 293 training images, so the reference every delta is measured
    against was computed from 14% of them, and the reference moved by 1.7 grey levels as a
    result. The train mean is the zero point of this whole analysis; it does not get sampled.
    """
    vals = []
    for p in paths:
        with Image.open(p) as im:
            vals.append(np.asarray(im.convert("L"), dtype=np.float64).mean())
    return float(np.mean(vals)) if vals else float("nan")


def measure(obj: str) -> dict:
    """Mean-intensity displacement per condition, against the object's own training images.

    The subset matters and is recorded, because the auditor and I initially disagreed on
    `wallplugs` and both of us were computing something defensible:

        bad only,  first 40 train   ->  shift_2 -21.6, underexposed  -6.1  (ratio 3.5)
        good only, all train        ->  shift_2 -24.1, underexposed -10.3  (ratio 2.3)
        good+bad,  all train        ->  shift_2 -23.6, underexposed  -8.8  (ratio 2.7)

    The third is canonical (D-057c): the condition is a property of the illumination, which
    is applied to every image of the scene set, so excluding the anomalous images throws
    away half the sample for no reason. `intensity_basis` below states which was used, so a
    future reader never has to guess.
    """
    train = sorted((DATA / obj / "train" / "good").glob("*.png"))
    base = mean_intensity(train)

    by_cond: dict[str, list[Path]] = {}
    for sub in ("good", "bad"):
        for p in sorted((DATA / obj / "test_public" / sub).glob("*.png")):
            by_cond.setdefault(condition_of(p), []).append(p)

    out = {}
    for cond, paths in sorted(by_cond.items()):
        m = mean_intensity(paths)
        out[cond] = {"mean_intensity": round(m, 2),
                     "delta_vs_train": round(m - base, 2),
                     "n_images": len(paths)}
    return {"train_mean_intensity": round(base, 2), "n_train": len(train),
            "intensity_basis": {
                "test_subset": "good+bad", "train_subset": "all",
                "n_train_used": len(train), "greyscale": "PIL convert('L'), ITU-R 601-2",
                "note": "canonical per D-057(c); see measure() docstring for the "
                        "alternatives and what each yields on wallplugs"},
            "conditions": out}


def regimes(meas: dict, thresh: float) -> dict[str, str]:
    """Measurement-derived regime per condition. `regular` is the reference, not a regime."""
    out = {}
    for cond, m in meas["conditions"].items():
        if cond == "regular":
            continue
        out[cond] = ("photometric" if abs(m["delta_vs_train"]) >= thresh
                     else "geometric")
    return out


def segf1_by_condition(obj: str) -> dict[str, float] | None:
    """B0 SegF1_micro per condition at native, from the existing shootout artefacts."""
    p = RES / f"shootout_{obj}_L3.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    return {c: r["SegF1_micro"] for c, r in d["rules"]["B0_raw"]["rows"].items()}


def regime_damage(seg: dict[str, float], assign: dict[str, str]) -> dict:
    """Mean SegF1 change relative to `regular`, per regime, in percent."""
    ref = seg.get("regular")
    if not ref:
        return {}
    out = {}
    for reg in ("geometric", "photometric"):
        conds = [c for c, r in assign.items() if r == reg and c in seg]
        if conds:
            out[reg] = {
                "conditions": sorted(conds),
                "pct_change": round(100.0 * (np.mean([seg[c] for c in conds]) - ref) / ref, 1),
            }
    return out


def main() -> int:
    report = {"threshold_grey_levels": PHOTOMETRIC_GREY_LEVELS, "objects": {}}
    print("=" * 88)
    print("MEAN INTENSITY SHIFT vs TRAIN, per condition, per object (grey levels, 0-255)")
    print("=" * 88)

    for obj in OBJECTS:
        if not (DATA / obj).exists():
            print(f"  {obj}: NO DATA")
            continue
        meas = measure(obj)
        assign = regimes(meas, PHOTOMETRIC_GREY_LEVELS)
        seg = segf1_by_condition(obj)

        cells = "  ".join(
            f"{c}={meas['conditions'][c]['delta_vs_train']:+.1f}"
            f"{'P' if assign.get(c) == 'photometric' else 'g' if c in assign else ''}"
            for c in meas["conditions"])
        print(f"\n{obj:12s} train={meas['train_mean_intensity']:.1f}")
        print(f"   {cells}")

        # Does the measurement agree with the label?
        mismatch = sorted(
            c for c, r in assign.items()
            if (r == "photometric") != (c in LABEL_PHOTOMETRIC))
        if mismatch:
            print(f"   LABEL DISAGREES on: {', '.join(mismatch)}")

        entry = {"measurement": meas, "regime_measured": assign,
                 "label_mismatch": mismatch}
        if seg:
            by_label = {c: ("photometric" if c in LABEL_PHOTOMETRIC else "geometric")
                        for c in seg if c != "regular"}
            entry["damage_by_label"] = regime_damage(seg, by_label)
            entry["damage_by_measurement"] = regime_damage(seg, assign)
        report["objects"][obj] = entry

    # ---------------------------------------------------------------- the two-regime table
    print("\n" + "=" * 88)
    print("SegF1 CHANGE vs `regular`, B0 at native, by regime")
    print("=" * 88)
    print(f"{'object':13s}{'--- by label ---':>26s}{'--- by measurement ---':>28s}")
    print(f"{'':13s}{'geo':>10s}{'photo':>10s}{'worse':>6s}{'geo':>12s}{'photo':>10s}{'worse':>6s}")
    counts = {"label": {"geometric": 0, "photometric": 0},
              "measured": {"geometric": 0, "photometric": 0}}
    for obj, e in report["objects"].items():
        if "damage_by_label" not in e:
            continue
        row = f"{obj:13s}"
        for key, tag in (("damage_by_label", "label"), ("damage_by_measurement", "measured")):
            d = e[key]
            g = d.get("geometric", {}).get("pct_change")
            p = d.get("photometric", {}).get("pct_change")
            if g is None or p is None:
                row += f"{'n/a':>10s}{'n/a':>10s}{'-':>6s}"
                continue
            worse = "geo" if g < p else "photo"
            counts[tag]["geometric" if g < p else "photometric"] += 1
            row += f"{g:>10.1f}{p:>10.1f}{worse:>6s}" if tag == "label" \
                else f"{g:>12.1f}{p:>10.1f}{worse:>6s}"
        print(row)
    print(f"\n  by label:       geometric worse on {counts['label']['geometric']}, "
          f"photometric worse on {counts['label']['photometric']}")
    print(f"  by measurement: geometric worse on {counts['measured']['geometric']}, "
          f"photometric worse on {counts['measured']['photometric']}")
    report["counts"] = counts

    # ------------------------------------------------------- is the threshold load-bearing?
    print("\n" + "=" * 88)
    print("SENSITIVITY: does the threshold choice change the assignment?")
    print("=" * 88)
    sweep = {}
    for t in (3.0, 4.0, 5.0, 6.0, 7.0, 10.0):
        n_mismatch = 0
        for obj, e in report["objects"].items():
            a = regimes(e["measurement"], t)
            n_mismatch += sum(1 for c, r in a.items()
                              if (r == "photometric") != (c in LABEL_PHOTOMETRIC))
        sweep[t] = n_mismatch
        print(f"   threshold {t:5.1f} grey levels -> {n_mismatch} label/measurement mismatches")
    report["threshold_sweep"] = sweep

    # ------------------------------------------------- the taxonomy-free version of C3
    # The sweep above shows no natural cut point, which says the binary split is the weak
    # part of the claim rather than where the line is drawn. C3's actual mechanism -- damage
    # tracks how far the illumination moved photometrically -- can be tested without any
    # taxonomy at all, by correlating measured intensity shift against measured damage over
    # every condition. That is the version a reviewer cannot argue with, so it is the one
    # that decides whether C3 survives.
    print("\n" + "=" * 88)
    print("TAXONOMY-FREE: |intensity shift| vs SegF1 damage, Spearman, per object and pooled")
    print("=" * 88)

    def spearman(x, y):
        # scipy, not hand-rolled: the hand-rolled t-CDF this replaced was wrong by 3%.
        return None if len(x) < 3 else round(float(stats.spearmanr(x, y).statistic), 3)

    pooled_x, pooled_y, per_obj_rho = [], [], {}
    for obj, e in report["objects"].items():
        seg = segf1_by_condition(obj)
        if not seg or "regular" not in seg:
            continue
        ref, xs, ys = seg["regular"], [], []
        for cond, m in e["measurement"]["conditions"].items():
            if cond == "regular" or cond not in seg:
                continue
            xs.append(abs(m["delta_vs_train"]))
            ys.append(100.0 * (seg[cond] - ref) / ref)
        if len(xs) < 3:
            print(f"   {obj:13s} n={len(xs)}  too few conditions")
            continue
        rho = spearman(np.array(xs), np.array(ys))
        per_obj_rho[obj] = rho
        pooled_x += xs
        pooled_y += ys
        print(f"   {obj:13s} n={len(xs)}  rho={rho:+.3f}"
              f"   (negative = more intensity shift, more damage)")

    pooled = spearman(np.array(pooled_x), np.array(pooled_y))
    neg = sum(1 for r in per_obj_rho.values() if r is not None and r < 0)
    n_obj, n_pool = len(per_obj_rho), len(pooled_x)

    # Two significance statements, because neither alone is adequate. The pooled rho treats
    # 39 conditions as independent, which they are not (conditions of one object share its
    # scenes), so it is the optimistic one; the sign test across objects respects the object
    # as the unit but throws away magnitude. If the mechanism were real, both should fire.
    t = abs(pooled) * math.sqrt((n_pool - 2) / (1 - pooled ** 2))
    p_pooled = float(2 * stats.t.sf(t, n_pool - 2))
    p_sign = sum(math.comb(n_obj, k) for k in range(neg, n_obj + 1)) / 2 ** n_obj

    print(f"\n   pooled over {n_pool} conditions: rho={pooled:+.3f}  "
          f"(t={t:.2f}, df={n_pool - 2}, two-tailed p={p_pooled:.3f})")
    print(f"   per-object rho negative on {neg} of {n_obj} objects  "
          f"(sign test, one-tailed p={p_sign:.3f})")
    print(f"   -> {'SIGNIFICANT' if p_pooled < 0.05 and p_sign < 0.05 else 'NOT SIGNIFICANT'}"
          f" at 0.05 on both")
    report["taxonomy_free"] = {"per_object_spearman": per_obj_rho,
                               "pooled_spearman": pooled,
                               "pooled_p_two_tailed": round(p_pooled, 4),
                               "n_conditions_pooled": n_pool,
                               "n_objects_negative": neg,
                               "n_objects": n_obj,
                               "sign_test_p_one_tailed": round(p_sign, 4),
                               "significant_on_both": bool(p_pooled < 0.05 and p_sign < 0.05)}

    out = RES / "condition_taxonomy.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nwrote {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
