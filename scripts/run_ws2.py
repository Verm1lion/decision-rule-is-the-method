"""WS-2: the decision-layer study on four VisA objects, 256^2 and native.

What travels (per the auditor's plan) and what does not: VisA has no illumination axis,
so C3 and the illumination half of K2 stay home. Each object runs at two resolutions --
256x256, the field's standard evaluation size, and native -- which carries the resolution
half of K2. K1 (always-reject), K3 (coverage without shift) and K5 (ECE collapse) come
from the same artefacts for free.

Carrier-input convention matches the MVTec ladder: the carrier input scales with the
evaluation size (patches = floor(h/14) * floor(w/14) at the eval resolution), because the
A-3 relaunch taught us what silently inheriting a default costs.

    python scripts/run_ws2.py
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import utf8_stdout  # noqa: F401,E402

OBJECTS = ["visa_pcb1", "visa_candle", "visa_cashew", "visa_macaroni1"]
OUT = ROOT / "results" / "ws2"


def native_hw(obj: str) -> tuple[int, int]:
    p = next((ROOT / "data" / obj / "test_public" / "bad").glob("*.png"))
    with Image.open(p) as im:
        w, h = im.size
    return h, w


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = []
    for obj in OBJECTS:
        h, w = native_hw(obj)
        jobs.append((obj, "ws2_256sq", 256, 256, (256 // 14) ** 2))
        jobs.append((obj, "ws2_native", h, w, (h // 14) * (w // 14)))

    todo = [j for j in jobs if not (OUT / f"shootout_{j[0]}{j[1]}.json").exists()]
    print(f"WS-2: {len(jobs) - len(todo)}/{len(jobs)} on disk, running {len(todo)}",
          flush=True)

    failed = []
    for i, (obj, tag, h, w, patches) in enumerate(todo, 1):
        cmd = [sys.executable, str(ROOT / "experiments" / "run_shootout.py"),
               "--object", obj, "--eval-size", str(h), str(w),
               "--carrier-patches", str(patches), "--tag", tag, "--out", str(OUT)]
        print(f"\n[{i}/{len(todo)}] {obj} {tag} {h}x{w} ({patches} patches)", flush=True)
        rc = subprocess.run(cmd, cwd=ROOT).returncode
        print(f"[{i}/{len(todo)}] {obj} {tag} rc={rc}", flush=True)
        if rc != 0:
            failed.append((obj, tag, rc))

    print(f"\ndone. {len(todo) - len(failed)} ok, {len(failed)} failed", flush=True)
    for obj, tag, rc in failed:
        print(f"  FAILED {obj} {tag} rc={rc}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
