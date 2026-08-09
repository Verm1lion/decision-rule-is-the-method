"""Does ClassF1 == 2p/(1+p) pin down the confusion table, or not?

A-3. The manuscript inferred a behaviour -- "the threshold never accepts a single good
image" -- from a scalar equality. The review gave a counter-example at 15 anomalous and 5
good images, so the inference is invalid in general. But "invalid in general" is not the
same as "invalid here": whether the equality pins the table down depends on the actual
per-object counts, and those are small integers.

Setting F1 = 2tp/(2tp+fp+fn) equal to the trivial 2B/(2B+G), with B anomalous and G good
images, and clearing denominators gives

    tp * G == B * (fp + fn)

so the question is whether (tp, fp, fn) = (B, G, 0) is the ONLY solution in range. This
script enumerates every integer solution per object. Costs no GPU: it is arithmetic on the
image counts.

    python scripts/trivial_line_identifiability.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import utf8_stdout  # noqa: F401,E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RES = ROOT / "results"

OBJECTS = ["can", "fabric", "fruit_jelly", "rice", "sheet_metal", "vial",
           "wallplugs", "walnuts"]


def counts(obj: str) -> dict[str, int]:
    """Per-condition good/bad image counts for test_public."""
    def by_cond(sub):
        out = {}
        for p in (DATA / obj / "test_public" / sub).glob("*.png"):
            out[re.sub(r"^\d+_", "", p.stem)] = out.get(re.sub(r"^\d+_", "", p.stem), 0) + 1
        return out
    return {"good": by_cond("good"), "bad": by_cond("bad")}


def solutions(B: int, G: int) -> list[tuple[int, int, int]]:
    """All (tp, fp, fn) with tp+fn == B, fp <= G, satisfying tp*G == B*(fp+fn)."""
    out = []
    for tp in range(B + 1):
        fn = B - tp
        # tp*G == B*(fp+fn)  ->  fp = tp*G/B - fn
        num = tp * G - B * fn
        if num < 0 or B == 0 or num % B:
            continue
        fp = num // B
        if 0 <= fp <= G:
            out.append((tp, fp, fn))
    return out


def main() -> int:
    print("=" * 84)
    print("Is the trivial-line equality identifiable? All integer (tp, fp, fn) that tie it.")
    print("=" * 84)
    report, all_identifiable = {}, True
    for obj in OBJECTS:
        if not (DATA / obj).exists():
            continue
        c = counts(obj)
        conds = sorted(set(c["good"]) | set(c["bad"]))
        # Every condition of an object carries the same scene set, so B and G are constant
        # across conditions; take the regular condition and assert the rest agree.
        B = c["bad"].get("regular", 0)
        G = c["good"].get("regular", 0)
        varies = any(c["bad"].get(k, 0) != B or c["good"].get(k, 0) != G for k in conds)
        sols = solutions(B, G)
        nontrivial = [s for s in sols if s != (B, G, 0)]
        ident = not nontrivial
        all_identifiable &= ident
        report[obj] = {"n_anomalous": B, "n_good": G, "n_solutions": len(sols),
                       "nontrivial": nontrivial[:6], "identifiable": ident,
                       "counts_vary_by_condition": varies}
        flag = "IDENTIFIABLE" if ident else f"{len(nontrivial)} other tables tie"
        print(f"\n{obj:13s} B={B:3d} good={G:3d}   {flag}")
        if nontrivial:
            show = ", ".join(f"(tp={t},fp={f},fn={n})" for t, f, n in nontrivial[:4])
            print(f"              e.g. {show}{' ...' if len(nontrivial) > 4 else ''}")
            for t, f, n in nontrivial[:4]:
                print(f"                   -> accepts {G - f} good image(s), "
                      f"misses {n} defect(s)")

    print("\n" + "=" * 84)
    if all_identifiable:
        print("Every object is identifiable: on THIS data the equality does force")
        print("(tp, fp, fn) = (B, G, 0), so the behavioural sentence is proved, not inferred.")
    else:
        bad = [o for o, r in report.items() if not r["identifiable"]]
        print(f"NOT identifiable on {len(bad)} of {len(report)} objects: {', '.join(bad)}.")
        print("The scalar equality is consistent with tables that accept good images, so the")
        print("behavioural sentence does NOT follow from it and must be measured or dropped.")
    print("=" * 84)

    p = RES / "trivial_line_identifiability.json"
    p.write_text(json.dumps({"objects": report, "all_identifiable": all_identifiable,
                             "note": "tp*G == B*(fp+fn) is the tie condition; see A-3."},
                            indent=2), encoding="utf-8")
    print(f"\nwrote {p.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
