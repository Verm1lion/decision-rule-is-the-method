"""Adapt four VisA objects to the layout run_shootout.py expects (WS-2).

VisA (Zou et al., ECCV 2022; CC BY 4.0, AWS Open Data) has no illumination axis, so each
adapted object carries exactly one condition, `regular`, and only the findings that do not
need the axis travel: K1 (always-reject), K3 (coverage without shift), K5 (ECE collapse),
and the 256^2-vs-native half of K2. The pipeline is untouched except for the
single-condition guard on the mixture block; this script only rearranges files.

Layout produced, per object o in {pcb1, candle, cashew, macaroni1}:

    data/visa_<o>/train/good/*.png                      official 1cls train minus holdout
    data/visa_<o>/validation/good/*.png                 40 held-out train images, rng(42)
    data/visa_<o>/test_public/good/<i>_regular.png      official 1cls test, label normal
    data/visa_<o>/test_public/bad/<i>_regular.png       official 1cls test, label anomaly
    data/visa_<o>/test_public/ground_truth/bad/<i>_regular_mask.png

Two declared choices, both mirroring MVTec AD 2 rather than optimising anything:
  * VisA has no validation split, so one is carved from train: 40 images, chosen by a
    seed-42 permutation. 40 sits inside the 19-48 range the benchmark itself provides,
    which keeps the finite-sample regime of the calibration comparable BY CONSTRUCTION.
  * Object choice is 1 PCB + 3 dissimilar types (candle: single object; cashew: organic;
    macaroni1: multi-instance bulk), per the WS-2 plan -- a generalisability signal, not a
    second full benchmark study.

JPGs are converted to PNG on copy because the pipeline globs *.png; masks are binarised
(>0). Writes results/visa_manifest.json with counts and hashes of the split lists.

    python scripts/prepare_visa.py            # expects dataset/visa/ already extracted
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import utf8_stdout  # noqa: F401,E402

SRC = ROOT / "dataset" / "visa"
OBJECTS = ["pcb1", "candle", "cashew", "macaroni1"]
N_VAL = 40
SEED = 42


def convert(src: Path, dst: Path, mask: bool = False) -> None:
    with Image.open(src) as im:
        if mask:
            arr = np.asarray(im.convert("L")) > 0
            Image.fromarray((arr * 255).astype(np.uint8)).save(dst)
        else:
            im.convert("RGB").save(dst)


def main() -> int:
    csv_path = SRC / "split_csv" / "1cls.csv"
    if not csv_path.exists():
        print(f"missing {csv_path} -- extract dataset/VisA_20220922.tar first")
        return 1

    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
    manifest = {"source": "VisA_20220922.tar, official split_csv/1cls.csv",
                "n_val_holdout": N_VAL, "seed": SEED, "objects": {}}

    for obj in OBJECTS:
        mine = [r for r in rows if r["object"] == obj]
        train = [r for r in mine if r["split"] == "train" and r["label"] == "normal"]
        test_n = [r for r in mine if r["split"] == "test" and r["label"] == "normal"]
        test_a = [r for r in mine if r["split"] == "test" and r["label"] == "anomaly"]
        if not train or not test_a:
            print(f"{obj}: unexpected split ({len(train)}/{len(test_n)}/{len(test_a)})")
            return 1

        # deterministic holdout: permute the SORTED train list under seed 42
        train_sorted = sorted(train, key=lambda r: r["image"])
        perm = np.random.default_rng(SEED).permutation(len(train_sorted))
        val_idx = set(perm[:N_VAL].tolist())

        base = ROOT / "data" / f"visa_{obj}"
        for sub in ("train/good", "validation/good", "test_public/good",
                    "test_public/bad", "test_public/ground_truth/bad"):
            (base / sub).mkdir(parents=True, exist_ok=True)

        for k, r in enumerate(train_sorted):
            sub = "validation/good" if k in val_idx else "train/good"
            convert(SRC / r["image"], base / sub / f"{k:04d}.png")
        for i, r in enumerate(sorted(test_n, key=lambda r: r["image"])):
            convert(SRC / r["image"], base / "test_public/good" / f"{i:03d}_regular.png")
        for i, r in enumerate(sorted(test_a, key=lambda r: r["image"])):
            convert(SRC / r["image"], base / "test_public/bad" / f"{i:03d}_regular.png")
            convert(SRC / r["mask"],
                    base / "test_public/ground_truth/bad" / f"{i:03d}_regular_mask.png",
                    mask=True)

        split_hash = hashlib.sha256(
            "\n".join(r["image"] for r in train_sorted).encode()).hexdigest()[:16]
        with Image.open(SRC / test_a[0]["image"]) as im:
            wh = im.size
        manifest["objects"][obj] = {
            "n_train": len(train_sorted) - N_VAL, "n_validation": N_VAL,
            "n_test_good": len(test_n), "n_test_bad": len(test_a),
            "native_wh": list(wh), "train_list_sha256_16": split_hash,
        }
        print(f"visa_{obj:10s} train={len(train_sorted) - N_VAL} val={N_VAL} "
              f"test={len(test_n)}g/{len(test_a)}b native={wh}")

    out = ROOT / "results" / "visa_manifest.json"
    out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"wrote {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
