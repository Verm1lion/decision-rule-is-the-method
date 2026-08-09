"""Render the B0-B3 shoot-out results as markdown tables.

    python scripts/report_shootout.py results/shootout_vial.json results/shootout_can.json
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "src"))
import utf8_stdout  # noqa: F401,E402  console is cp1254 here; see src/utf8_stdout.py
import json
import sys
from pathlib import Path

GEOMETRIC = ("shift_1", "shift_2", "shift_3", "shift_4")
PHOTOMETRIC = ("overexposed", "underexposed")

def regime(cond):
    if cond in GEOMETRIC:
        return "geometric"
    if cond in PHOTOMETRIC:
        return "photometric"
    return "baseline"

def pct(new, old):
    return float("nan") if not old else (new / old - 1) * 100

def main(paths):
    for path in paths:
        d = json.loads(Path(path).read_text())
        obj = d["object"]
        conds = d["conditions"]
        rules = d["rules"]

        print(f"\n## {obj}\n")
        print(f"Evaluated at **{d['eval_size'][0]}×{d['eval_size'][1]} "
              f"({d['eval_mp']:.3f} MP)**, native "
              f"{d['native_size'][0]}×{d['native_size'][1]} ({d['native_mp']:.3f} MP) — "
              f"**{d['downscale_area']:.1f}× area downscale**. "
              f"Carrier input {d['carrier']['input'][0]}×{d['carrier']['input'][1]}, "
              f"bank {d['carrier']['bank_size']:,} patches. "
              f"n = **{d['n_scenes']} scenes**, {d['n_boot']} paired bootstrap replicates, "
              f"seed {d['seed']}.\n")

        # ---- point estimates per rule
        print("### Point estimates\n")
        print("| rule | condition | regime | AucPro | SegF1 micro | SegF1 /img | ClassF1 | "
              "always-reject | ECE | flagged % |")
        print("|---|---|---|---|---|---|---|---|---|---|")
        for rn, r in rules.items():
            for c in conds:
                row = r["rows"][c]
                print(f"| {rn} | {c} | {regime(c)} | {row['AucPro_0.05']:.4f} | "
                      f"{row['SegF1_micro']:.4f} | {row['SegF1_per_image']:.4f} | "
                      f"{row['ClassF1']:.4f} | {row['ClassF1_always_reject']:.4f} | "
                      f"{row['ECE']:.4f} | {row['flagged_pct']:.2f} |")

        # ---- regime summary
        print("\n### Damage by regime, relative to `regular` (point estimates)\n")
        print("| rule | regime | ΔAucPro % | ΔSegF1 % | ΔECE % | SegF1 @ regular |")
        print("|---|---|---|---|---|---|")
        recovery = {}
        for rn, r in rules.items():
            base = r["rows"]["regular"]
            for name, group in (("geometric", GEOMETRIC), ("photometric", PHOTOMETRIC)):
                g = [c for c in group if c in r["rows"]]
                if not g:
                    continue
                a = sum(pct(r["rows"][c]["AucPro_0.05"], base["AucPro_0.05"]) for c in g) / len(g)
                s = sum(pct(r["rows"][c]["SegF1_micro"], base["SegF1_micro"]) for c in g) / len(g)
                e = sum(pct(r["rows"][c]["ECE"], base["ECE"]) for c in g) / len(g)
                print(f"| {rn} | {name} | {a:+.2f} | {s:+.2f} | {e:+.2f} | "
                      f"{base['SegF1_micro']:.4f} |")
                recovery.setdefault(name, {})[rn] = s

        # ---- the headline question
        print("\n### How much photometric damage does each rule recover?\n")
        b0 = recovery["photometric"]["B0_raw"]
        print(f"B0 loses **{-b0:.1f}%** of its regular SegF1 under photometric shift. "
              "Recovery is measured as the reduction in that relative loss.\n")
        print("| rule | ΔSegF1 % under photometric | damage vs B0 | recovered |")
        print("|---|---|---|---|")
        for rn, s in recovery["photometric"].items():
            rec = (1 - s / b0) * 100 if b0 else float("nan")
            print(f"| {rn} | {s:+.2f} | {s/b0:.2f}× | **{rec:+.1f}%** |")

        # ---- paired CIs
        print("\n### Paired scene bootstrap — Δ = regular − condition, 95% CI\n")
        print("A CI excluding 0 means the condition genuinely changes the metric. "
              "Marginal (unpaired) intervals overlap heavily here; the paired ones need not.\n")
        print("| rule | condition | ΔSegF1 micro [CI] | sig | ΔAucPro [CI] | sig | ΔECE [CI] | sig |")
        print("|---|---|---|---|---|---|---|---|")
        for rn, r in rules.items():
            for c in conds:
                if c == "regular":
                    continue
                dl = r["paired_deltas"][c]

                def f(m, _dl=dl):
                    x = _dl[m]
                    star = "**yes**" if x["excludes_zero"] else "no"
                    return f"{x['point']:+.4f} [{x['lo']:+.4f}, {x['hi']:+.4f}]", star

                a, sa = f("SegF1_micro")
                b, sb = f("AucPro_0.05")
                e, se = f("ECE")
                print(f"| {rn} | {c} | {a} | {sa} | {b} | {sb} | {e} | {se} |")

if __name__ == "__main__":
    main(sys.argv[1:] or ["results/shootout_vial.json"])
