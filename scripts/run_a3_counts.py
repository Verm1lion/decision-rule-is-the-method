"""A-3 follow-up: measure the image-level confusion counts on the five unidentifiable objects.

D-057(b), auditor-approved and deliberately bounded: test_public only, native resolution,
existing pipeline, five objects, one session.

`scripts/trivial_line_identifiability.py` showed that ClassF1 landing exactly on the trivial
line forces the reject-everything table on only three of the eight objects. On the other five
the equality is consistent with tables that accept good images, so the behavioural sentence
has to be measured. run_shootout now stores `n_good_accepted` and `n_anomalous_missed`
per condition, so this is the same pipeline with the counts written out.

Writes to a separate tag rather than overwriting the L3 artefacts, which gives a free
reproducibility check: everything except the new count fields should come back identical.

    python scripts/run_a3_counts.py
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import utf8_stdout  # noqa: F401,E402

# The five objects where the trivial-line equality does NOT identify the confusion table.
TARGETS = ["can", "fruit_jelly", "vial", "wallplugs", "walnuts"]
TAG = "a3counts"
OUT = ROOT / "results" / "a3"


def l3_config(obj: str) -> tuple[int, int, int]:
    """(eval_h, eval_w, carrier_patches), all read from the L3 artefact being reproduced.

    The first launch of this script hard-coded only the eval size and let the carrier fall
    back to the default 1,400 patches -- but the L3 protocol scaled the CARRIER input with
    the eval size (can: 11,607 patches at 1022x2226), so the maps differed and the
    reproducibility check in a3_verdict.py failed on 250 shared scalars. Everything this
    run must match is recorded in the artefact, so read it from there and hard-code
    nothing.
    """
    import json
    d = json.loads((ROOT / "results" / f"shootout_{obj}_L3.json").read_text("utf-8"))
    eh, ew = d["eval_size"]
    ch, cw = d["carrier"]["input"]
    return eh, ew, (ch // 14) * (cw // 14)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    todo = [o for o in TARGETS if not (OUT / f"shootout_{o}{TAG}.json").exists()]
    print(f"A-3 counts: {len(TARGETS) - len(todo)}/{len(TARGETS)} on disk, "
          f"running {len(todo)}", flush=True)

    failed = []
    for i, obj in enumerate(todo, 1):
        h, w, patches = l3_config(obj)
        cmd = [sys.executable, str(ROOT / "experiments" / "run_shootout.py"),
               "--object", obj, "--eval-size", str(h), str(w),
               "--carrier-patches", str(patches),
               "--tag", TAG, "--out", str(OUT)]
        print(f"\n[{i}/{len(todo)}] {obj} at {h}x{w}, {patches} carrier patches", flush=True)
        rc = subprocess.run(cmd, cwd=ROOT).returncode
        print(f"[{i}/{len(todo)}] {obj} rc={rc}", flush=True)
        if rc != 0:
            failed.append((obj, rc))

    print(f"\ndone. {len(todo) - len(failed)} ok, {len(failed)} failed", flush=True)
    for obj, rc in failed:
        print(f"  FAILED {obj} rc={rc}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
