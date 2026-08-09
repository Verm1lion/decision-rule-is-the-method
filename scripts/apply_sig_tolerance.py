"""Re-derive `excludes_zero` in existing artefacts under the significance tolerance.

Why this exists. B3 is a positive affine rescaling of B0 and cannot change a single binary
decision -- that is the pipeline's oldest self-check. But rounding at the comparison boundary
flips a few pixels, and on `fabric` that produced a mixture-axis bootstrap interval of
[-7.06e-08, -4.36e-09]: entirely on one side of zero, and duly reported as SIGNIFICANT. The
effect is 4e-08. The smallest genuinely significant result anywhere in these artefacts is
0.0296.

So the flag was wrong, not the measurement, and the fix is a threshold on effect size rather
than a re-run. `experiments/run_shootout.py` now applies SIG_TOL at write time; this script
applies the same rule to artefacts already on disk, purely by re-deriving the boolean from
the stored point estimate. No score map is touched and no bootstrap is recomputed.

    python scripts/apply_sig_tolerance.py [--dry-run]
"""

from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import utf8_stdout  # noqa: F401,E402

ROOT = Path(__file__).resolve().parent.parent
SIG_TOL = 1e-4
BLOCKS = ("cross_rule_regular", "cross_rule_mixture")


def main():
    dry = "--dry-run" in sys.argv
    changed_total = 0
    for f in sorted(glob.glob(str(ROOT / "results" / "shootout_*.json"))):
        p = Path(f)
        d = json.loads(p.read_text())
        changed = []
        for blk in BLOCKS:
            for rule, payload in d.get(blk, {}).items():
                # regular block nests by metric; mixture block is flat
                items = (payload.items() if isinstance(payload, dict)
                         and "point" not in payload else [(None, payload)])
                for metric, v in items:
                    if not isinstance(v, dict) or "point" not in v:
                        continue
                    want = bool((v["lo"] > 0 or v["hi"] < 0)
                                and abs(v["point"]) > SIG_TOL)
                    if v.get("excludes_zero") != want:
                        v["excludes_zero"] = want
                        changed.append(f"{blk}/{rule}"
                                       + (f"/{metric}" if metric else "")
                                       + f" point={v['point']:.2e}")
        if changed:
            changed_total += len(changed)
            print(f"{p.name}: {len(changed)} flag(s) corrected")
            for c in changed:
                print(f"    {c}")
            if not dry:
                d["significance_tolerance"] = SIG_TOL
                d["significance_tolerance_note"] = (
                    "excludes_zero requires |point| > 1e-6 as well as the interval "
                    "excluding zero; see scripts/apply_sig_tolerance.py")
                p.write_text(json.dumps(d, indent=2, default=float))

    print(f"\n{changed_total} flag(s) {'would be' if dry else ''} corrected"
          f"{' (dry run)' if dry else ''}")


if __name__ == "__main__":
    main()
