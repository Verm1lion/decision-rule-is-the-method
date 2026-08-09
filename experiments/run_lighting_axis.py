"""Faz 1 headline experiment: what the illumination shift does to a FIXED threshold.

The threshold is calibrated once, on the anomaly-free `validation` split, which is
`regular`-only -- exactly the deployment situation. It is then held fixed while the test
condition changes from `regular` through `shift_1..k` to `over/underexposed`.

The prediction under test (D-017): AucPro degrades gently because the anomaly *map* is
fairly robust, while SegF1 degrades much harder because the *decision* is not. If that does
not happen, contribution C3 is in trouble and the report has to say so in capitals.

Confidence intervals are bootstrapped over SCENES, never over images: each scene appears
under 4-7 conditions and those are not independent observations
(notes/dataset_structure.md §5).

    python experiments/run_lighting_axis.py --object vial
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "eval"))

from carrier import Carrier, CarrierConfig  # noqa: E402
from metrics import (  # noqa: E402
    always_reject_f1,
    auc_pro,
    class_f1,
    expected_calibration_error,
    mu_plus_k_sigma,
    scene_bootstrap,
    seg_f1,
)

NAME_RE = re.compile(r"^(\d+)_(.+)$")


def parse_split(d: Path) -> dict[str, list[tuple[str, Path]]]:
    """-> {condition: [(scene_index, path)]}"""
    out = defaultdict(list)
    for p in sorted(d.glob("*.png")):
        m = NAME_RE.match(p.stem)
        if m:
            out[m.group(2)].append((m.group(1), p))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--object", default="vial")
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--eval-size", type=int, nargs=2, default=(475, 350),
                    help="H W at which metrics are computed (downscaled for tractability)")
    ap.add_argument("--k", type=float, default=3.0, help="k in the mu + k*sigma threshold")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    args = ap.parse_args()

    obj = args.object
    root = args.data / obj
    if not root.is_dir():
        sys.exit(f"not found: {root}  (extract dataset/{obj}.tar.gz into {args.data})")

    eh, ew = args.eval_size
    cfg = CarrierConfig()
    print(f"object={obj}  device={cfg.device}  input={cfg.height}x{cfg.width} "
          f"grid={cfg.grid}  eval={eh}x{ew}  seed={cfg.seed}")
    if cfg.device == "cpu":
        print("WARNING: running on CPU. This is slow but the numbers are identical.")

    train = sorted((root / "train" / "good").glob("*.png"))
    val = sorted((root / "validation" / "good").glob("*.png"))
    good = parse_split(root / "test_public" / "good")
    bad = parse_split(root / "test_public" / "bad")
    gt_dir = root / "test_public" / "ground_truth" / "bad"

    conditions = sorted(set(good) | set(bad))
    print(f"train={len(train)}  validation={len(val)}  conditions={conditions}")
    print(f"scenes: good={len(good[conditions[0]])}  bad={len(bad[conditions[0]])}\n")

    carrier = Carrier(cfg)
    info = carrier.fit(train)
    print("carrier fitted:", json.dumps(info))
    if cfg.device == "cuda":
        print(f"peak GPU memory after fit: "
              f"{torch.cuda.max_memory_allocated()/1e9:.2f} GB of "
              f"{torch.cuda.get_device_properties(0).total_memory/1e9:.2f} GB")

    # ---- threshold, calibrated ONCE on regular-only anomaly-free validation
    t0 = time.time()
    val_maps = carrier.score(val, (eh, ew))
    threshold = mu_plus_k_sigma(list(val_maps), k=args.k)
    vmin, vmax = float(val_maps.min()), float(val_maps.max())
    print(f"\nvalidation maps: {val_maps.shape}  range [{vmin:.4f}, {vmax:.4f}]  "
          f"({time.time()-t0:.0f}s)")
    print(f"threshold mu+{args.k}sigma = {threshold:.6f}   "
          f"(= quantile {float((val_maps < threshold).mean()):.6f} of validation pixels)\n")

    # ---- per condition
    rows = []
    per_condition_detail = {}
    for cond in conditions:
        t0 = time.time()
        bad_items = bad.get(cond, [])
        good_items = good.get(cond, [])
        bad_paths = [p for _, p in bad_items]
        good_paths = [p for _, p in good_items]

        maps_bad = carrier.score(bad_paths, (eh, ew))
        maps_good = carrier.score(good_paths, (eh, ew))

        gts = []
        for idx, _ in bad_items:
            m = Image.open(gt_dir / f"{idx}_{cond}_mask.png").resize((ew, eh), Image.NEAREST)
            gts.append(np.asarray(m) > 0)
        gts_good = [np.zeros((eh, ew), dtype=bool)] * len(good_paths)

        all_maps = list(maps_bad) + list(maps_good)
        all_gts = gts + gts_good
        all_scenes = [f"{i}" for i, _ in bad_items] + [f"g{i}" for i, _ in good_items]
        labels = [True] * len(bad_paths) + [False] * len(good_paths)

        preds = [m > threshold for m in all_maps]
        ap05 = auc_pro(list(maps_bad), gts)
        f1_micro = seg_f1(preds, all_gts, "micro")
        f1_img = seg_f1(preds, all_gts, "per_image")
        cf1 = class_f1(all_maps, labels, threshold)

        # Uncalibrated "probability": the raw score min-max scaled with the validation
        # range. This is the naive score->probability map whose miscalibration is the whole
        # point of the project. It is NOT a calibrated probability and is not claimed to be.
        scaled = np.clip((np.stack(all_maps) - vmin) / max(vmax - vmin, 1e-9), 0, 1)
        gt_stack = np.stack(all_gts)
        sub = slice(None, None, 7)     # subsample pixels; ECE over ~10M px is needlessly slow
        ece = expected_calibration_error(scaled.ravel()[sub], gt_stack.ravel()[sub], 15)
        ece_a = expected_calibration_error(scaled.ravel()[sub], gt_stack.ravel()[sub], 15,
                                           adaptive=True)

        # Scene-level bootstrap for SegF1(micro).
        by_scene = {s: (p, g) for s, p, g in zip(all_scenes, preds, all_gts)}

        def stat(scene_ids, _by=by_scene):
            ps = [_by[s][0] for s in scene_ids]
            gs = [_by[s][1] for s in scene_ids]
            return seg_f1(ps, gs, "micro")

        ci = scene_bootstrap(all_scenes, stat, n_boot=args.n_boot, seed=cfg.seed)

        rows.append({
            "condition": cond,
            "AucPro_0.05": ap05,
            "SegF1_micro": f1_micro,
            "SegF1_micro_lo": ci.lo,
            "SegF1_micro_hi": ci.hi,
            "SegF1_per_image": f1_img,
            "ClassF1": cf1,
            "ClassF1_always_reject": always_reject_f1(labels),
            "ECE": ece,
            "AdaECE": ece_a,
            "pred_positive_rate": float(np.mean([p.mean() for p in preds])),
            "n_scenes": len(all_scenes),
        })
        per_condition_detail[cond] = {"seconds": round(time.time() - t0, 1)}
        print(f"  {cond:14s} AucPro={ap05:.4f}  SegF1={f1_micro:.4f} "
              f"[{ci.lo:.4f},{ci.hi:.4f}]  ClassF1={cf1:.4f}  ECE={ece:.4f}  "
              f"({time.time()-t0:.0f}s)")

    # ---- report
    base = next(r for r in rows if r["condition"] == "regular")
    print(f"\n{'condition':<14} {'AucPro':>8} {'dAucPro':>8} {'SegF1':>8} {'dSegF1':>8} "
          f"{'SegF1/img':>10} {'ClassF1':>8} {'ECE':>7} {'AdaECE':>7} {'pos%':>7}")
    for r in rows:
        print(f"{r['condition']:<14} {r['AucPro_0.05']:8.4f} "
              f"{r['AucPro_0.05']-base['AucPro_0.05']:+8.4f} "
              f"{r['SegF1_micro']:8.4f} {r['SegF1_micro']-base['SegF1_micro']:+8.4f} "
              f"{r['SegF1_per_image']:10.4f} {r['ClassF1']:8.4f} "
              f"{r['ECE']:7.4f} {r['AdaECE']:7.4f} {r['pred_positive_rate']*100:6.2f}%")

    shifted = [r for r in rows if r["condition"] != "regular"]
    d_auc = float(np.mean([base["AucPro_0.05"] - r["AucPro_0.05"] for r in shifted]))
    d_seg = float(np.mean([base["SegF1_micro"] - r["SegF1_micro"] for r in shifted]))
    rel_auc = d_auc / base["AucPro_0.05"] * 100 if base["AucPro_0.05"] else float("nan")
    rel_seg = d_seg / base["SegF1_micro"] * 100 if base["SegF1_micro"] else float("nan")

    print(f"\nmean degradation from `regular` over {len(shifted)} shifted conditions:")
    print(f"  AucPro_0.05 : {d_auc:+.4f} absolute  ({rel_auc:+.1f}% relative)")
    print(f"  SegF1       : {d_seg:+.4f} absolute  ({rel_seg:+.1f}% relative)")
    verdict = ("SUPPORTS C3: the thresholded decision degrades relatively more than the map"
               if rel_seg > rel_auc else
               "!!! DOES NOT SUPPORT C3: the map degrades at least as much as the decision. "
               "Report this prominently -- a negative result here reshapes the paper.")
    print(f"  -> {verdict}")

    args.out.mkdir(exist_ok=True)
    payload = {
        "object": obj, "config": cfg.__dict__, "eval_size": [eh, ew], "k": args.k,
        "threshold": threshold, "validation_range": [vmin, vmax],
        "carrier": info, "rows": rows,
        "degradation": {"AucPro_abs": d_auc, "AucPro_rel_pct": rel_auc,
                        "SegF1_abs": d_seg, "SegF1_rel_pct": rel_seg},
        "verdict": verdict,
        "timing": per_condition_detail,
    }
    dest = args.out / f"lighting_axis_{obj}.json"
    dest.write_text(json.dumps(payload, indent=2, default=str))
    print(f"\nwrote {dest}")


if __name__ == "__main__":
    main()
