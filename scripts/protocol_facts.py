"""Every number the Protocol section quotes about the data and the carrier.

Added after a stale value was found in the manuscript: the peak GPU figure said
0.69--1.53 GB, which was the range over a partial sweep. Over all eight objects it is
0.69--2.22 GB. Prose cannot be generated the way tables can, so the next best thing is an
artefact to check it against.

    python scripts/protocol_facts.py
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "src"))
import utf8_stdout  # noqa: F401,E402  console is cp1254 here; see src/utf8_stdout.py
import glob
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
IN_SCOPE = {"vial", "fabric", "sheet_metal", "walnuts", "rice", "fruit_jelly", "wallplugs"}
IMG = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}

def count(d: Path) -> int:
    return sum(1 for p in d.rglob("*")
               if p.suffix.lower() in IMG and "ground_truth" not in p.parts)

def main():
    objs = {}
    for f in sorted(glob.glob(str(RES / "shootout_*_L3.json"))):
        d = json.loads(Path(f).read_text())
        o = d["object"]
        root = ROOT / "data" / o
        objs[o] = {
            "in_scope": o in IN_SCOPE,
            "n_scenes_test_public": d["n_scenes"],
            "n_conditions": len(d["conditions"]),
            "eval_mp": d["eval_mp"],
            "native_size_hw": d["native_size"],
            "carrier_input_hw": d["carrier"]["input"],
            "peak_gpu_gb": d["carrier"].get("peak_gpu_gb"),
            "bank_size": d["carrier"]["bank_size"],
            "n_train": count(root / "train"),
            "n_validation": count(root / "validation"),
            "n_test_public": count(root / "test_public"),
        }

    def rng(key, subset=None):
        vals = [v[key] for k, v in objs.items()
                if v[key] is not None and (subset is None or v["in_scope"] == subset)]
        return [min(vals), max(vals)]

    ladder = []
    for tag in ("_L1", "_L2", "_L3"):
        p = RES / f"shootout_vial{tag}.json"
        if p.exists():
            ladder.append(round(json.loads(p.read_text())["eval_mp"], 3))
    ladder.sort()

    n_scenes = sum(v["n_scenes_test_public"] for v in objs.values())
    n_images = sum(v["n_test_public"] for v in objs.values())

    payload = {
        "note": "Source of record for the numbers quoted in the Protocol section prose.",
        "n_objects": len(objs),
        "test_public": {
            "n_images": n_images,
            "n_scenes": n_scenes,
            "inflation_images_per_scene": round(n_images / n_scenes, 2),
            "scenes_per_object_range_all": rng("n_scenes_test_public"),
            "scenes_per_object_range_in_scope": rng("n_scenes_test_public", True),
            "conditions_per_object_range": rng("n_conditions"),
        },
        "validation": {
            "n_per_object_range": rng("n_validation"),
            "per_object": {k: v["n_validation"] for k, v in objs.items()},
        },
        "resolution": {
            "eval_mp_range": [round(x, 2) for x in rng("eval_mp")],
            "vial_ladder_mp": ladder,
        },
        "compute": {
            "peak_gpu_gb_range": rng("peak_gpu_gb"),
            "peak_gpu_gb_per_object": {k: v["peak_gpu_gb"] for k, v in objs.items()},
        },
        "objects": objs,
    }
    dest = RES / "protocol_facts.json"
    dest.write_text(json.dumps(payload, indent=2))

    t, c = payload["test_public"], payload["compute"]
    print(f"test_public: {t['n_images']} images / {t['n_scenes']} scenes "
          f"= {t['inflation_images_per_scene']}x inflation")
    print(f"  scenes per object: {t['scenes_per_object_range_all']} all, "
          f"{t['scenes_per_object_range_in_scope']} in scope")
    print(f"  conditions per object: {t['conditions_per_object_range']}")
    print(f"validation images per object: {payload['validation']['n_per_object_range']}")
    print(f"eval MP: {payload['resolution']['eval_mp_range']}   "
          f"vial ladder: {payload['resolution']['vial_ladder_mp']}")
    print(f"peak GPU GB: {c['peak_gpu_gb_range']}")
    print(f"wrote {dest.relative_to(ROOT)}")

if __name__ == "__main__":
    main()
