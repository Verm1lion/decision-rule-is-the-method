"""Harness anchor: PatchCore-WRN50 on all eight objects at 256x256.

D-055(e). The anchor was pre-registered on EfficientAD; that carrier turned out to need a
distilled teacher and 70,000 training iterations per object, so the auditor approved swapping
in PatchCore, which is also a published MVTec AD 2 baseline and which we already have running
and validated from WS-1. The bars carried over unchanged except one, which was replaced
because it could not fail:

  ordinal   (GATE)     Spearman >= 0.60 between our per-object AucPro_0.05 on test_public
                       and the published PatchCore column of Table 7 (TEST_priv), n = 8.
  signature (GATE)     our PatchCore's SegF1/AucPro ratio must be the lowest or second-lowest
                       among the carrier/rule combinations we have measured. The published
                       PatchCore drops 7.8x from AucPro to SegF1 (results/mvtec_published
                       _patchcore.json) and that transformation loss is the fingerprint.
  level     (reported) mean absolute per-object AucPro difference. Not a gate: the splits
                       and the thresholds both differ.

  The old "agreement on the always-reject set, >= 6/8" bar was DROPPED by the auditor: the
  published PatchCore is below the trivial line in 16 of 16 Table 12 cells and ours will be
  too, so the bar passes automatically. A gate that cannot fail is worse than no gate.

Reported whatever it shows (D-053), and labelled weak evidence.

    python scripts/run_anchor.py            # runs any object not already on disk
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import utf8_stdout  # noqa: F401,E402

OBJECTS = ["can", "fabric", "fruit_jelly", "rice", "sheet_metal", "vial",
           "wallplugs", "walnuts"]
TAG = "anchor256"
CARRIER = "patchcore_wrn50"
OUT = ROOT / "results" / "anchor"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    todo = [o for o in OBJECTS
            if not (OUT / f"shootout_{o}_{TAG}_{CARRIER}.json").exists()]
    print(f"anchor: {len(OBJECTS) - len(todo)}/{len(OBJECTS)} already on disk, "
          f"running {len(todo)}", flush=True)

    failed = []
    for i, obj in enumerate(todo, 1):
        cmd = [sys.executable, str(ROOT / "experiments" / "run_shootout.py"),
               "--object", obj, "--carrier", CARRIER,
               "--eval-size", "256", "256", "--tag", TAG, "--out", str(OUT)]
        print(f"\n[{i}/{len(todo)}] {obj}", flush=True)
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
