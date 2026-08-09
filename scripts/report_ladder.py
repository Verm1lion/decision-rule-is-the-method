"""Does the Faz 1-2 story survive a change of evaluation resolution?

Everything so far was measured at 1/16 of native area. That is the largest remaining threat
to external validity: if the two-regime finding or the B0-vs-B1 result is an artefact of
downsampling, the conclusions are worthless and we need to know now.

Two questions, both answered with numbers rather than adjectives:

  Q1 two regimes  -- is geometric shift still ~free and photometric shift still costly?
  Q2 B0 vs B1     -- does a per-image z-score still recover most of the photometric damage?

    python scripts/report_ladder.py results/shootout_vial_L1.json \
                                    results/shootout_vial_L2.json \
                                    results/shootout_vial_L3.json
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "src"))
import utf8_stdout  # noqa: F401,E402  console is cp1254 here; see src/utf8_stdout.py
import json
import sys
from pathlib import Path

def pct(new, old):
    return float("nan") if not old else (new / old - 1) * 100

def load(paths):
    out = []
    for p in paths:
        d = json.loads(Path(p).read_text())
        out.append(d)
    return sorted(out, key=lambda d: d["eval_mp"])

def main(paths):
    levels = load(paths)
    obj = levels[0]["object"]
    print(f"# Resolution ladder — {obj}\n")

    print("| level | eval | MP | downscale | carrier input | patches/img | bank | "
          "peak GPU | B3≡B0 |")
    print("|---|---|---|---|---|---|---|---|---|")
    for d in levels:
        c = d["carrier"]
        sc = d["rules"].get("_selfcheck", {}) if isinstance(d["rules"], dict) else {}
        dis = sc.get("b3_vs_b0_pixel_disagreement")
        dis_s = "n/a" if dis is None else (f"{dis:.1e}" if dis else "exact")
        print(f"| L{levels.index(d)+1} | {d['eval_size'][0]}×{d['eval_size'][1]} | "
              f"{d['eval_mp']:.3f} | {d['downscale_area']:.1f}× | "
              f"{c['input'][0]}×{c['input'][1]} | {c['patches_per_image']:,} | "
              f"{c['bank_size']:,} | {c.get('peak_gpu_gb', '?')} GB | {dis_s} |")

    geo = [c for c in levels[0]["conditions"] if c.startswith("shift")]
    pho = [c for c in levels[0]["conditions"] if "exposed" in c]

    print("\n## Q1 — do the two regimes survive?\n")
    print("| level | rule | SegF1 regular | ΔSegF1 geo % | ΔSegF1 photo % | AucPro regular |")
    print("|---|---|---|---|---|---|")
    for i, d in enumerate(levels, 1):
        for rn in ("B0_raw", "B1_per_image_z"):
            r = d["rules"][rn]
            b = r["rows"]["regular"]["SegF1_micro"]
            g = sum(r["rows"][c]["SegF1_micro"] for c in geo) / len(geo)
            p = sum(r["rows"][c]["SegF1_micro"] for c in pho) / len(pho)
            print(f"| L{i} | {rn} | {b:.4f} | {pct(g,b):+.1f} | {pct(p,b):+.1f} | "
                  f"{r['rows']['regular']['AucPro_0.05']:.4f} |")

    print("\n## Q2 — does B1 still recover the photometric damage?\n")
    print("| level | B0 ΔSegF1 photo % | B1 ΔSegF1 photo % | recovered | "
          "B0 photo Δ excludes 0 | B1 photo Δ excludes 0 |")
    print("|---|---|---|---|---|---|")
    verdicts = []
    for i, d in enumerate(levels, 1):
        out = {}
        for rn in ("B0_raw", "B1_per_image_z"):
            r = d["rules"][rn]
            b = r["rows"]["regular"]["SegF1_micro"]
            out[rn] = sum(pct(r["rows"][c]["SegF1_micro"], b) for c in pho) / len(pho)
        rec = (1 - out["B1_per_image_z"] / out["B0_raw"]) * 100 if out["B0_raw"] else float("nan")
        sig = {}
        for rn in ("B0_raw", "B1_per_image_z"):
            sig[rn] = sum(
                1 for c in pho
                if d["rules"][rn]["paired_deltas"][c]["SegF1_micro"]["excludes_zero"])
        print(f"| L{i} | {out['B0_raw']:+.1f} | {out['B1_per_image_z']:+.1f} | "
              f"**{rec:+.1f}%** | {sig['B0_raw']}/{len(pho)} | "
              f"{sig['B1_per_image_z']}/{len(pho)} |")
        verdicts.append((i, out["B0_raw"], rec, sig["B0_raw"]))

    print("\n## Verdict\n")
    b0_losses = [v[1] for v in verdicts]
    recs = [v[2] for v in verdicts]
    print(f"* B0 photometric loss across levels: "
          f"{', '.join(f'{x:+.1f}%' for x in b0_losses)}")
    print(f"* B1 recovery across levels:         "
          f"{', '.join(f'{x:+.1f}%' for x in recs)}")
    if all(x < -10 for x in b0_losses):
        print("* Two-regime finding **holds** at every level: photometric shift costs B0 "
              "more than 10% of its SegF1 everywhere.")
    else:
        print("* ⚠ Two-regime finding **does NOT hold** at every level — see the table.")
    if all(x > 50 for x in recs):
        print("* B1 recovery **holds** at every level (>50% everywhere).")
    else:
        print("* ⚠ B1 recovery **does NOT hold** at every level — this changes C1.")

    print("\n## Conditional coverage — achieved / nominal false-positive area rate\n")
    print("Threshold set at the (1−q) quantile of the *validation* score distribution, so a "
          "well-behaved rule flags about q of each test image's normal pixels. "
          "**Ratio 1.00 is perfect; >1 means over-flagging.**\n")
    d = levels[-1]
    print(f"At the highest level (L{len(levels)}, {d['eval_mp']:.3f} MP):\n")
    conds = d["conditions"]
    for rn in ("B0_raw", "B1_per_image_z", "B2_quantile_map"):
        cov = d["rules"][rn].get("coverage")
        if not cov:
            continue
        print(f"\n**{rn}**\n")
        print("| nominal q | " + " | ".join(conds) + " |")
        print("|---" * (len(conds) + 1) + "|")
        for q in sorted(cov, key=float):
            cells = [f"{cov[q][c]['ratio_to_nominal']:.2f}×" for c in conds]
            print(f"| {float(q)*100:.1f}% | " + " | ".join(cells) + " |")

if __name__ == "__main__":
    main(sys.argv[1:])
