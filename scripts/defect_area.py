"""Measure the defect-area distribution of MVTec AD 2 test_public.

Written because the manuscript quoted "defect area on this benchmark is 0.01%-6.75%", which
is a **Real-IAD** statistic (notes/sota_methods.md line 311) that reached us through
experiments/run_shootout.py, where it was attributed to "the dataset paper". The MVTec AD 2
paper (refs/pdf/2503.21622.pdf) contains no defect-area distribution at all -- the string
"6.75" does not occur in it, and its only defect-size remark points the other way ("a defect
size of 10 pixels in a 5MP image", i.e. 0.0002%).

The claim is load-bearing: it is why the median and q90 of an image's score distribution are
described as normal-dominated, which is the design rationale for the C2 rule. So it gets
measured rather than deleted.

Fractions are of the FULL image, computed on the native-resolution ground-truth masks of the
anomalous test_public images. Good images are excluded -- their defect area is zero by
construction and would only drag the quantiles down.

    python scripts/defect_area.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import utf8_stdout  # noqa: F401,E402  console is cp1254 here

ROOT = Path(__file__).resolve().parent.parent
OBJECTS = ["can", "fabric", "fruit_jelly", "rice", "sheet_metal", "vial", "wallplugs",
           "walnuts"]
IN_SCOPE = {"vial", "fabric", "sheet_metal", "walnuts", "rice", "fruit_jelly", "wallplugs"}


def main():
    per_obj, pooled = {}, []
    for obj in OBJECTS:
        gt_dir = ROOT / "data" / obj / "test_public" / "ground_truth" / "bad"
        if not gt_dir.is_dir():
            print(f"[{obj}] no ground truth, skipping")
            continue
        fracs = []
        for p in sorted(gt_dir.glob("*_mask.png")):
            a = np.asarray(Image.open(p))
            if a.ndim == 3:
                a = a[..., 0]
            fracs.append(float((a > 0).mean()))
        if not fracs:
            continue
        f = np.asarray(fracs)
        per_obj[obj] = {
            "n_anomalous_images": int(f.size),
            "min": float(f.min()), "max": float(f.max()),
            "median": float(np.median(f)),
            "q01": float(np.quantile(f, 0.01)), "q99": float(np.quantile(f, 0.99)),
            "mean": float(f.mean()),
            "in_scope": obj in IN_SCOPE,
        }
        pooled.append(f)
        print(f"[{obj:13s}] n={f.size:4d}  "
              f"min {f.min()*100:8.4f}%  median {np.median(f)*100:7.4f}%  "
              f"max {f.max()*100:7.3f}%")

    allf = np.concatenate(pooled)
    payload = {
        "note": ("Defect area as a fraction of the full image, from native-resolution "
                 "test_public ground-truth masks of anomalous images only. Replaces a "
                 "figure previously quoted from Real-IAD by mistake; see D-050."),
        "unit": "fraction of image pixels labelled anomalous",
        "per_object": per_obj,
        "pooled": {
            "n_anomalous_images": int(allf.size),
            "min": float(allf.min()), "max": float(allf.max()),
            "median": float(np.median(allf)), "mean": float(allf.mean()),
            "q01": float(np.quantile(allf, 0.01)),
            "q05": float(np.quantile(allf, 0.05)),
            "q95": float(np.quantile(allf, 0.95)),
            "q99": float(np.quantile(allf, 0.99)),
            "frac_of_images_under_10pct": float((allf < 0.10).mean()),
        },
    }
    dest = ROOT / "results" / "defect_area.json"
    dest.write_text(json.dumps(payload, indent=2))

    q = payload["pooled"]
    print(f"\npooled over {q['n_anomalous_images']} anomalous images:")
    print(f"  min    {q['min']*100:.5f}%   1st pct {q['q01']*100:.4f}%   "
          f"median {q['median']*100:.4f}%")
    print(f"  95th   {q['q95']*100:.3f}%   99th   {q['q99']*100:.3f}%   "
          f"max    {q['max']*100:.3f}%")
    print(f"  under 10% of the image: {q['frac_of_images_under_10pct']*100:.1f}% of images")
    print(f"wrote {dest.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
