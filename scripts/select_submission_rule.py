"""S1: choose the decision rule to submit, by measurement rather than intuition.

The leaderboard target is mean(SegF1_private, SegF1_private_mixed). We cannot see those
splits, so we need a proxy built from `test_public`, where the same two situations exist:

    private        <-> `regular`            (training illumination)
    private_mixed  <-> the other conditions (seen and unseen lighting, mixed per image)

The dataset paper says test_private_mixed contains "both seen and unseen lighting
conditions, randomly selected for each test image". So the closest proxy to SegF1Mixed is
the mean of SegF1 over the non-regular conditions, and the submission objective is

    proxy = 0.5 * SegF1(regular) + 0.5 * mean_over_shifted(SegF1)

This is a proxy, not the target: `test_public` scenes are not the private scenes, the
condition mixture is ours rather than the server's, and n is 20-27 scenes. It is still a
measurement, which is what the choice has to be based on.

    python scripts/select_submission_rule.py results/shootout_vial_L3.json ...
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "src"))
import utf8_stdout  # noqa: F401,E402  console is cp1254 here; see src/utf8_stdout.py
import json
import sys
from pathlib import Path

import numpy as np

def main(paths):
    per_obj = {}
    for p in paths:
        d = json.loads(Path(p).read_text())
        conds = d["conditions"]
        shifted = [c for c in conds if c != "regular"]
        rows = {}
        for rn, r in d["rules"].items():
            if rn.startswith("_"):
                continue
            reg = r["rows"]["regular"]["SegF1_micro"]
            mix = float(np.mean([r["rows"][c]["SegF1_micro"] for c in shifted]))
            rows[rn] = {
                "SegF1_regular": reg,
                "SegF1_shifted_mean": mix,
                "proxy": 0.5 * reg + 0.5 * mix,
                "AucPro_regular": r["rows"]["regular"]["AucPro_0.05"],
            }
        per_obj[d["object"]] = {"eval_mp": d["eval_mp"], "rules": rows}

    print("# S1 - submission rule selection\n")
    print("proxy = 0.5 * SegF1(regular) + 0.5 * mean SegF1(shifted conditions)")
    print("stand-in for the leaderboard's mean(SegF1_private, SegF1_private_mixed)\n")

    for obj, d in per_obj.items():
        print(f"## {obj}  ({d['eval_mp']:.3f} MP, native)\n")
        print("| rule | SegF1 regular | SegF1 shifted | **proxy** | AucPro regular |")
        print("|---|---|---|---|---|")
        for rn, v in sorted(d["rules"].items(), key=lambda kv: -kv[1]["proxy"]):
            print(f"| {rn} | {v['SegF1_regular']:.4f} | {v['SegF1_shifted_mean']:.4f} | "
                  f"**{v['proxy']:.4f}** | {v['AucPro_regular']:.4f} |")
        print()

    # Every rule must be averaged over the SAME objects. Some artefacts predate C2, and
    # averaging a rule over {vial} against another over {vial, can} makes the rule that is
    # missing from the hard object look best. Restrict to the objects where all rules exist.
    names = sorted(set.intersection(*[set(d["rules"]) for d in per_obj.values()]))
    dropped = sorted({r for d in per_obj.values() for r in d["rules"]} - set(names))
    common = sorted(per_obj)
    print(f"## Macro over the {len(common)} object(s) where every rule is present: "
          f"{', '.join(common)}\n")
    if dropped:
        incomplete = {r: sorted(o for o, d in per_obj.items() if r in d["rules"])
                      for r in dropped}
        print(f"!! excluded from the macro (not present in every artefact): "
              + "; ".join(f"`{r}` only in {v}" for r, v in incomplete.items()))
        print("  Those objects must be re-run before the comparison is complete.\n")
    print("| rule | mean proxy | mean SegF1 regular | mean SegF1 shifted |")
    print("|---|---|---|---|")
    macro = {}
    for rn in names:
        vals = [d["rules"][rn] for d in per_obj.values()]
        macro[rn] = float(np.mean([v["proxy"] for v in vals]))
        print(f"| {rn} | **{macro[rn]:.4f}** | "
              f"{np.mean([v['SegF1_regular'] for v in vals]):.4f} | "
              f"{np.mean([v['SegF1_shifted_mean'] for v in vals]):.4f} |")

    win = max(macro, key=macro.get)
    order = sorted(macro.items(), key=lambda kv: -kv[1])
    print(f"\n**Winner: `{win}`** (proxy {macro[win]:.4f})")
    if len(order) > 1:
        margin = order[0][1] - order[1][1]
        print(f"margin over `{order[1][0]}`: {margin:+.4f} "
              f"({margin / max(order[1][1], 1e-9) * 100:+.1f}% relative)")
        print("\nNote the margin against the paired-bootstrap noise level before treating")
        print("this as decisive; on 20-27 scenes a small margin is not a real difference.")

if __name__ == "__main__":
    main(sys.argv[1:])
