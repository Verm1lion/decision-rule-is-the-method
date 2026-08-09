"""Map the MVTec AD 2 archive structure without extracting anything.

Reads `tar -tzf` listings and reports, per object:
  * test_public scene count (good / bad) and the set of illumination conditions
  * whether every scene exists under every condition
  * which conditions have ground-truth masks
  * the condition distribution of train / validation (the paper claims regular-only)
  * whether test_private and test_private_mixed index roots agree
  * totals compared against Table 4 of the dataset paper

The headline output is the EFFECTIVE SAMPLE SIZE: test_public is scenes x conditions, and
the conditions of one scene are not independent observations. Confidence intervals must be
bootstrapped over scenes.

Usage:
    python scripts/map_dataset_structure.py <dir-of-listings>
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "src"))
import utf8_stdout  # noqa: F401,E402  console is cp1254 here; see src/utf8_stdout.py
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

OBJECTS = [
    "can", "fabric", "fruit_jelly", "rice",
    "sheet_metal", "vial", "wallplugs", "walnuts",
]

# Table 4 of arXiv:2503.21622v1 -- (train, val, pub_good, pub_bad, priv, priv_mixed)
PAPER_TABLE4 = {
    "can":         (412, 46,  72,  90, 321, 321),
    "fabric":      (387, 43,  66,  90, 314, 314),
    "fruit_jelly": (263, 37,  20,  60, 255, 255),
    "rice":        (313, 35,  42,  90, 277, 277),
    "sheet_metal": (137, 19,  24,  90, 142, 142),
    "vial":        (291, 41,  35, 105, 276, 276),
    "wallplugs":   (293, 33,  60,  90, 232, 232),
    "walnuts":     (432, 48,  60,  90, 228, 228),
}

# "<idx>_<condition>.png" -- condition may itself contain underscores (shift_1).
NAME_RE = re.compile(r"^(\d+)_(.+)\.png$")

def parse(listing: Path):
    """-> {split_path: [(index, condition, filename)]} keyed by the dir under the object."""
    out = defaultdict(list)
    for line in listing.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip().replace("\\", "/")
        if not line or line.endswith("/"):
            continue
        parts = line.split("/")
        if len(parts) < 3:
            continue
        rel = "/".join(parts[1:-1])          # drop the object dir and the filename
        fname = parts[-1]
        m = NAME_RE.match(fname)
        if not m:
            out[rel].append((None, None, fname))
            continue
        out[rel].append((m.group(1), m.group(2), fname))
    return out

def main(listing_dir):
    listing_dir = Path(listing_dir)
    print("# MVTec AD 2 archive structure\n")
    print("Derived from `tar -tzf` listings only; nothing was extracted.\n")

    eff_n = {}
    mismatches = []

    for obj in OBJECTS:
        f = listing_dir / f"{obj}.txt"
        if not f.exists():
            print(f"## {obj}\n\nLISTING MISSING\n")
            continue
        splits = parse(f)
        print(f"## {obj}\n")

        # ---- condition inventory per split
        rows = []
        for split in sorted(splits):
            entries = splits[split]
            conds = Counter(c for _, c, _ in entries if c)
            idxs = {i for i, _, _ in entries if i}
            unnamed = sum(1 for i, _, _ in entries if i is None)
            rows.append((split, len(entries), len(idxs), len(conds),
                         ", ".join(f"{k}×{v}" for k, v in sorted(conds.items())), unnamed))

        w = max(len(r[0]) for r in rows)
        print(f"| {'split'.ljust(w)} | files | scenes | cond | condition histogram |")
        print(f"|{'-'*(w+2)}|-------|--------|------|---------------------|")
        for split, nf, ni, nc, hist, unnamed in rows:
            note = f" (+{unnamed} unparsed)" if unnamed else ""
            print(f"| {split.ljust(w)} | {nf:5d} | {ni:6d} | {nc:4d} | {hist}{note} |")
        print()

        # ---- completeness: is every scene present under every condition?
        for split in sorted(splits):
            entries = [(i, c) for i, c, _ in splits[split] if i and c]
            if not entries:
                continue
            per_scene = defaultdict(set)
            for i, c in entries:
                per_scene[i].add(c)
            shapes = Counter(frozenset(v) for v in per_scene.values())
            if len(shapes) > 1:
                print(f"  ! {split}: scenes do NOT all share the same condition set — "
                      f"{len(shapes)} distinct sets")
                for s, n in shapes.most_common(4):
                    print(f"      {n:4d} scene(s): {sorted(s)}")
                print()

        # ---- private index-root agreement
        p = {i for i, _, _ in splits.get("test_private", []) if i}
        pm = {i for i, _, _ in splits.get("test_private_mixed", []) if i}
        if p or pm:
            sym = (p ^ pm)
            print(f"  test_private ({len(p)}) vs test_private_mixed ({len(pm)}) index roots: "
                  f"{'IDENTICAL' if not sym else f'DIFFER by {len(sym)}'}")

        # ---- ground truth coverage
        gt = {k: v for k, v in splits.items() if "ground_truth" in k}
        for k, v in sorted(gt.items()):
            conds = sorted({c for _, c, _ in v if c})
            print(f"  {k}: {len(v)} masks over conditions {conds}")

        # ---- compare against Table 4
        tr = len(splits.get("train/good", []))
        va = len(splits.get("validation/good", []))
        pg = len(splits.get("test_public/good", []))
        pb = len(splits.get("test_public/bad", []))
        got = (tr, va, pg, pb, len(p), len(pm))
        want = PAPER_TABLE4[obj]
        labels = ["train", "val", "pub_good", "pub_bad", "private", "private_mixed"]
        bad = [f"{labels[i]}: got {got[i]} WANT {want[i]}" for i in range(6) if got[i] != want[i]]
        if bad:
            print(f"  ** TABLE 4 MISMATCH ** {'; '.join(bad)}")
            mismatches.append((obj, bad))
        else:
            print("  Table 4: all six counts match")

        # ---- effective n
        pub_scenes_good = len({i for i, _, _ in splits.get("test_public/good", []) if i})
        pub_scenes_bad = len({i for i, _, _ in splits.get("test_public/bad", []) if i})
        n_cond = len({c for _, c, _ in splits.get("test_public/bad", []) if c}) or 1
        eff_n[obj] = (pub_scenes_good, pub_scenes_bad, n_cond, pg + pb)
        print(f"  EFFECTIVE n (test_public) = {pub_scenes_good + pub_scenes_bad} scenes "
              f"({pub_scenes_bad} anomalous) x {n_cond} conditions = {pg + pb} images")
        print()

    print("\n## Effective sample size — the number that governs every confidence interval\n")
    print("| object | good scenes | bad scenes | conditions | images | effective n |")
    print("|---|---|---|---|---|---|")
    for obj, (g, b, c, tot) in eff_n.items():
        print(f"| {obj} | {g} | {b} | {c} | {tot} | **{g+b}** |")
    tg = sum(v[0] for v in eff_n.values())
    tb = sum(v[1] for v in eff_n.values())
    ti = sum(v[3] for v in eff_n.values())
    print(f"| **total** | {tg} | {tb} | — | {ti} | **{tg+tb}** |")

    print("\n## Table 4 reconciliation\n")
    if mismatches:
        for obj, bad in mismatches:
            print(f"* **{obj}**: {'; '.join(bad)}")
    else:
        print("All 8 objects match Table 4 of arXiv:2503.21622v1 on all six counts.")

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "listings")
