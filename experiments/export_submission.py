"""Score test_private / test_private_mixed and write an upload-ready submission folder.

This is the only code in the repository that touches the hidden splits. It reads their
pixels and writes anomaly maps; it does NOT read any label, and no hyper-parameter,
threshold or rule is chosen here. Everything it needs -- the carrier configuration, the
decision rule, the threshold -- is fixed beforehand from `train` and `validation` only
(D-047 for the rule choice, made on test_public).

Output layout, verbatim from scripts/mvtec_official/utils.py DIRECTORY_STRUCTURE:

    <out>/anomaly_images/<object>/test_private/000_regular.tiff        float16
    <out>/anomaly_images/<object>/test_private_mixed/000_mixed.tiff    float16
    <out>/anomaly_images_thresholded/<object>/test_private/000_regular.png    binary
    <out>/anomaly_images_thresholded/<object>/test_private_mixed/000_mixed.png

Both folders carry the SAME rule: the .tiff holds the rule-transformed continuous score and
the .png is that score thresholded. Writing a raw .tiff beside a transformed .png would mean
the server's AucPro and its SegF1 describe two different methods.

TIFFs are written float16 with LZMA compression. That was verified byte-exact against the
uncompressed array and accepted by the official checker (D-048), and it is the difference
between a 16.5 GB and a 24.6 GB upload.

    python experiments/export_submission.py --out outputs/submission_C2
    python experiments/export_submission.py --out outputs/sub_test --objects vial --limit 4
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from carrier import Carrier, CarrierConfig  # noqa: E402
from run_shootout import RULES  # noqa: E402  -- one definition of each rule, not two

SPLITS = {"test_private": "regular", "test_private_mixed": "mixed"}
BATCH = 8       # images scored per carrier call; see the note in export_object()

# Native (W, H) per object, from notes/dataset_structure.md. The carrier patch target keeps
# the token grid at native scale, exactly as in the L3 sweep, so the submitted maps come from
# the same configuration the paper measures.
NATIVE = {
    "can":         (2232, 1024),
    "fabric":      (2448, 2048),
    "fruit_jelly": (2100, 1520),
    "rice":        (2448, 2048),
    "sheet_metal": (4224, 1056),
    "vial":        (1400, 1900),
    "wallplugs":   (2448, 2048),
    "walnuts":     (2448, 2048),
}


def export_object(obj, rule_name, out, data, limit=None):
    w, h = NATIVE[obj]
    patches = (w // 14) * (h // 14)
    root = data / obj
    if not root.is_dir():
        raise SystemExit(f"not extracted: {root}")

    aspect = w / h
    gh = max(1, round((patches / aspect) ** 0.5))
    gw = max(1, round(gh * aspect))
    cfg = CarrierConfig(height=gh * 14, width=gw * 14)

    train = sorted((root / "train" / "good").glob("*.png"))
    val = sorted((root / "validation" / "good").glob("*.png"))

    t0 = time.time()
    carrier = Carrier(cfg)
    info = carrier.fit(train)
    info["batch"] = carrier.auto_batch()
    print(f"[{obj}] carrier in={cfg.height}x{cfg.width} eval={h}x{w} "
          f"bank={info['bank_size']:,} fit={time.time()-t0:.0f}s", flush=True)

    # Reference statistics and threshold: validation only, never test.
    val_raw = list(carrier.score(val, (h, w)))
    pooled_val = np.concatenate([m.ravel() for m in val_raw])
    ref = {
        "val_quantile_grid": np.quantile(pooled_val, np.linspace(0, 1, 2001)).astype(np.float32),
        "val_q90": float(np.quantile(pooled_val, 0.90)),
        "val_q995": float(np.quantile(pooled_val, 0.995)),
    }
    rule = RULES[rule_name]
    val_t = rule(val_raw, val_raw, ref)[1]
    pv = np.concatenate([m.ravel() for m in val_t])
    thr = float(pv.mean() + 3.0 * pv.std())
    del val_raw, val_t, pooled_val, pv
    print(f"[{obj}] rule={rule_name} threshold={thr:.6f}", flush=True)

    manifest = {"object": obj, "rule": rule_name, "threshold": thr,
                "carrier_input": [cfg.height, cfg.width], "eval_size": [h, w],
                "seed": cfg.seed, "n_train": len(train), "n_val": len(val), "splits": {}}

    import tifffile

    for split, tag in SPLITS.items():
        paths = sorted((root / split).glob("*.png"))
        if limit:
            paths = paths[:limit]
        d_tiff = out / "anomaly_images" / obj / split
        d_png = out / "anomaly_images_thresholded" / obj / split
        d_tiff.mkdir(parents=True, exist_ok=True)
        d_png.mkdir(parents=True, exist_ok=True)

        t1 = time.time()
        n_flagged = 0
        # Score in batches. An earlier version passed one path at a time, which forced
        # batch_size=1 through the memory-bank scan and cost 6.9 s/image against 1.7 s/image
        # batched -- the dominant cost of the whole export, far above LZMA (0.40 s) or the
        # PNG (0.03 s). Batch of 8 native maps is ~160 MB of RAM.
        for i in range(0, len(paths), BATCH):
            group = paths[i : i + BATCH]
            maps = list(carrier.score(group, (h, w)))
            # Every rule returns (transformed_test, transformed_val) and iterates both, so
            # the second argument must be an empty list rather than None.
            trans = rule(maps, [], ref)[0]
            for p, t in zip(group, trans):
                a = np.asarray(t, dtype=np.float32)
                if not np.isfinite(a).all():
                    raise SystemExit(f"{p}: non-finite score, refusing to write")
                # float16 max is 65504; the rules are scale-free but clip defensively so the
                # checker's NaN/Inf test cannot fail on an overflow to inf.
                a16 = np.clip(a, -65000.0, 65000.0).astype(np.float16)
                tifffile.imwrite(d_tiff / f"{p.stem}.tiff", a16, compression="LZMA")
                mask = (a > thr).astype(np.uint8) * 255
                n_flagged += int(mask.any())
                # optimize=True buys 0.8 kB on a 5 kB mask for 2.5x the encode time.
                Image.fromarray(mask).save(d_png / f"{p.stem}.png")

        manifest["splits"][split] = {
            "n_images": len(paths), "suffix": tag,
            "n_images_with_any_flagged_pixel": n_flagged,
            "seconds": round(time.time() - t1, 1),
        }
        print(f"[{obj}/{split}] {len(paths)} maps in {time.time()-t1:.0f}s, "
              f"{n_flagged}/{len(paths)} have at least one flagged pixel", flush=True)

    if torch.cuda.is_available():
        manifest["peak_gpu_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    return manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rule", default="C2_robust_conformal", choices=sorted(RULES))
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--objects", nargs="*", default=sorted(NATIVE))
    ap.add_argument("--limit", type=int, default=None,
                    help="first N images per split; for a smoke test only")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    # The manifest must NOT live inside the submission folder. The official checker calls
    # compare_found_vs_required(dirs, set(), submission_path) with an EMPTY required-files
    # set and raises SubmissionException("Superfluous files: ...") on anything at the root,
    # so a manifest there fails the real gate at the very end of a multi-hour export. It
    # goes beside the folder instead.
    mpath = args.out.parent / f"{args.out.name}_manifest.json"
    manifest = json.loads(mpath.read_text()) if mpath.exists() else {
        "rule": args.rule, "objects": {},
        "note": ("Generated by experiments/export_submission.py. No label from any private "
                 "split was read; no parameter was chosen on any private split."),
    }
    if manifest["rule"] != args.rule:
        raise SystemExit(f"{mpath} was built with rule {manifest['rule']}, not {args.rule}. "
                         "Mixing rules in one submission is a silent error -- use a new "
                         "output folder.")

    for obj in args.objects:
        if obj in manifest["objects"] and not args.limit:
            print(f"[{obj}] already exported, skipping", flush=True)
            continue
        manifest["objects"][obj] = export_object(obj, args.rule, args.out, args.data,
                                                 args.limit)
        mpath.write_text(json.dumps(manifest, indent=2))
        print(f"[{obj}] done, manifest updated", flush=True)

    total = sum(f.stat().st_size for f in args.out.rglob("*") if f.is_file())
    print(f"\n{len(manifest['objects'])}/8 objects, {total/1e9:.2f} GB on disk")
    print(f"manifest: {mpath}")
    stray = sorted(p.name for p in args.out.iterdir() if p.is_file())
    if stray:
        print(f"WARNING: {stray} sit at the submission root. The official checker rejects "
              f"superfluous files there -- move them out before checking.")
    print(f"next: python scripts/check_submission.py {args.out}")


if __name__ == "__main__":
    main()
