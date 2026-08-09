"""Re-run the remaining in-scope objects so every one has the mixture-axis paired test.

F-1(4) asked for `sheet_metal`, because the paper had argued that the `regular`-only paired
test was the wrong axis for that object specifically. It was: C2 goes from -0.0236
[-0.1304, +0.0589] (not significant) to -0.0935 [-0.1710, -0.0321] (significant).

That result cannot be reported on its own. Running a corrected test on the single object
where the correction was predicted to help, and reporting only that, is selection. Either
every in-scope object gets the mixture axis or none of them can be quoted on it. This script
runs the other six.

Each object is skipped if its artefact already carries `cross_rule_mixture`, so an
interrupted run resumes at object granularity.

    python scripts/rerun_mixture_axis.py
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import utf8_stdout  # noqa: F401,E402

ROOT = Path(__file__).resolve().parent.parent

# (eval H, eval W, carrier-patches) -- identical to the L3 command lines in REPRODUCE.md,
# so the re-run reproduces every existing value and only adds the new block.
OBJECTS = {
    "vial":        (1900, 1400, 13600),
    "fabric":      (2048, 2448, 25550),
    "walnuts":     (2048, 2448, 25550),
    "rice":        (2048, 2448, 25550),
    "fruit_jelly": (1520, 2100, 16092),
    "wallplugs":   (2048, 2448, 25550),
}


def main():
    todo = []
    for obj in OBJECTS:
        p = ROOT / "results" / f"shootout_{obj}_L3.json"
        if p.exists() and "cross_rule_mixture" in json.loads(p.read_text()):
            print(f"[{obj}] already has cross_rule_mixture, skipping", flush=True)
            continue
        todo.append(obj)
    print(f"to run: {todo}", flush=True)

    for obj in todo:
        h, w, patches = OBJECTS[obj]
        t = time.time()
        print(f"[{obj}] starting {h}x{w}", flush=True)
        r = subprocess.run(
            [sys.executable, "-u", str(ROOT / "experiments" / "run_shootout.py"),
             "--object", obj, "--eval-size", str(h), str(w),
             "--carrier-patches", str(patches), "--n-boot", "1000", "--tag", "_L3"],
            cwd=str(ROOT), capture_output=True, text=True, errors="replace")
        if r.returncode != 0:
            print(f"[{obj}] FAILED rc={r.returncode}\n{r.stdout[-2500:]}\n{r.stderr[-1500:]}",
                  flush=True)
            continue
        for line in r.stdout.splitlines():
            if "mixture cost" in line:
                print(f"[{obj}] {line.strip()}", flush=True)
        print(f"[{obj}] done in {time.time()-t:.0f}s", flush=True)

    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
