"""K1 across every published baseline, at zero compute cost.

The paper currently replicates the always-reject identity on our own carrier (7/8 objects)
and notes it holds for DSR in the benchmark's published table. But MVTec publishes Table 12
in full: per-object ClassF1 for SEVEN baselines on both private splits, at 256x256. Those
seven span memory-bank, student-teacher, normalising-flow and reconstruction architectures.

That is a far stronger carrier-independence test for K1 than running two or three new
detectors ourselves, and it needs no GPU at all -- which is the point of this script.

Numbers transcribed from refs/pdf/2503.21622.pdf Table 12 (verified against the PDF text,
2026-07-26). The trivial line is 2p/(1+p) with p the anomalous fraction of each object's
private split, from Table 4.

    python scripts/published_always_reject.py
"""

from __future__ import annotations

import json
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import utf8_stdout  # noqa: F401,E402

ROOT = Path(__file__).resolve().parent.parent

# TABLE 12, "priv / priv,mix". Copied character for character from the PDF.
TABLE12 = {
    "can":         {"PatchCore": (41.4, 57.8), "RD": (50.9, 66.5), "RD++": (51.1, 65.9),
                    "EfficientAD": (57.5, 67.1), "MSFlow": (15.0, 64.4),
                    "SimpleNet": (48.2, 67.0), "DSR": (70.8, 70.8)},
    "fabric":      {"PatchCore": (1.1, 1.1), "RD": (74.0, 74.4), "RD++": (78.0, 76.9),
                    "EfficientAD": (73.4, 73.3), "MSFlow": (55.8, 68.9),
                    "SimpleNet": (65.4, 72.9), "DSR": (73.1, 73.1)},
    "fruit_jelly": {"PatchCore": (9.3, 8.3), "RD": (84.1, 84.1), "RD++": (85.8, 85.2),
                    "EfficientAD": (84.2, 84.2), "MSFlow": (64.1, 78.6),
                    "SimpleNet": (84.6, 84.3), "DSR": (83.8, 83.8)},
    "rice":        {"PatchCore": (2.2, 2.2), "RD": (78.8, 78.8), "RD++": (78.0, 78.5),
                    "EfficientAD": (79.2, 79.2), "MSFlow": (53.5, 77.5),
                    "SimpleNet": (69.8, 76.3), "DSR": (79.0, 79.0)},
    "sheet_metal": {"PatchCore": (1.9, 1.9), "RD": (43.4, 44.4), "RD++": (35.8, 43.2),
                    "EfficientAD": (86.4, 85.1), "MSFlow": (65.1, 74.9),
                    "SimpleNet": (82.0, 83.4), "DSR": (85.5, 85.5)},
    "vial":        {"PatchCore": (4.0, 4.0), "RD": (83.3, 83.5), "RD++": (83.7, 83.5),
                    "EfficientAD": (83.5, 83.5), "MSFlow": (75.6, 81.8),
                    "SimpleNet": (84.8, 83.7), "DSR": (83.5, 83.5)},
    "wallplugs":   {"PatchCore": (1.4, 0.0), "RD": (73.9, 73.9), "RD++": (72.2, 73.4),
                    "EfficientAD": (74.0, 73.6), "MSFlow": (4.2, 53.4),
                    "SimpleNet": (69.1, 73.4), "DSR": (74.1, 73.9)},
    "walnuts":     {"PatchCore": (2.9, 4.3), "RD": (78.2, 77.3), "RD++": (79.5, 77.2),
                    "EfficientAD": (76.1, 76.1), "MSFlow": (75.6, 76.6),
                    "SimpleNet": (82.6, 76.3), "DSR": (74.4, 74.4)},
}

# Trivial always-reject line 2p/(1+p) per object, from notes/sota_methods.md, derived from
# the split composition in Table 4. Same scenes in both private splits, so one line each.
TRIVIAL = {"can": 70.82, "fabric": 73.13, "fruit_jelly": 83.83, "rice": 79.04,
           "sheet_metal": 85.48, "vial": 83.54, "wallplugs": 73.91, "walnuts": 74.38}

METHODS = ["PatchCore", "RD", "RD++", "EfficientAD", "MSFlow", "SimpleNet", "DSR"]
# The published table is printed to one decimal, so "exact" can only mean "agrees to the
# printed precision". 0.05 is half a printed unit.
TOL = 0.05


def main():
    rows, hits = {}, {}
    for m in METHODS:
        exact = above = below = 0
        detail = []
        for obj, tri in TRIVIAL.items():
            for k, split in enumerate(("private", "mixed")):
                v = TABLE12[obj][m][k]
                d = v - tri
                tag = "==" if abs(d) <= TOL else ("+" if d > 0 else "-")
                if tag == "==":
                    exact += 1
                elif tag == "+":
                    above += 1
                else:
                    below += 1
                detail.append({"object": obj, "split": split, "ClassF1": v,
                               "trivial": tri, "delta": round(d, 2), "verdict": tag})
        rows[m] = {"exact": exact, "above": above, "below": below,
                   "n": exact + above + below, "detail": detail}
        hits[m] = exact

    print("K1 across the benchmark's seven published baselines (Table 12, 256x256)")
    print("'exact' = ClassF1 equals the trivial always-reject line to the printed precision\n")
    print(f"{'method':<13} {'exact':>7} {'above':>7} {'below':>7}   of 16 (8 objects x 2 splits)")
    print("-" * 62)
    for m in METHODS:
        r = rows[m]
        print(f"{m:<13} {r['exact']:>7} {r['above']:>7} {r['below']:>7}")
    tot_exact = sum(hits.values())
    tot = sum(r["n"] for r in rows.values())
    print("-" * 62)
    print(f"{'TOTAL':<13} {tot_exact:>7} {sum(r['above'] for r in rows.values()):>7} "
          f"{sum(r['below'] for r in rows.values()):>7}   of {tot}")
    n_meth = sum(1 for m in METHODS if hits[m] > 0)
    print(f"\nbaselines with at least one exact match: {n_meth} of {len(METHODS)}")
    print("baselines scoring at or below trivial on every object/split: "
          + str([m for m in METHODS if rows[m]["above"] == 0]))

    dest = ROOT / "results" / "published_always_reject.json"
    dest.write_text(json.dumps({
        "source": "refs/pdf/2503.21622.pdf Table 12 (ClassF1, 256x256, priv / priv_mix)",
        "trivial_line": "2p/(1+p) per object, from notes/sota_methods.md",
        "tolerance": TOL,
        "note": ("Zero-compute carrier-independence test for K1. The seven baselines span "
                 "memory-bank (PatchCore), student-teacher (RD, RD++, EfficientAD), "
                 "normalising-flow (MSFlow), and reconstruction (DSR, SimpleNet) families."),
        "per_method": rows,
    }, indent=2))
    print(f"wrote {dest.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
