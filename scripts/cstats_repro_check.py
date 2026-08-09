"""A-3-style reproduction guard for the C-block Colab runs (D-071).

The cstats runs re-execute the published pipeline with the published config on a
different GPU/torch stack. Before anything derived from them enters the paper, every
scalar the tagged artefacts SHARE with the published L3 artefacts is compared leaf
by leaf: rules -> threshold / rows (all metrics, all conditions) / coverage
(ratio_to_nominal, all q, all conditions). Cross-hardware float drift is expected;
what this records is HOW MUCH, so the claim "same experiment, per-scene values
written out" rests on a measurement instead of an assumption.

    python scripts/cstats_repro_check.py --dir <incoming_results_dir>
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "src"))
import utf8_stdout  # noqa: F401,E402
import argparse
import json

ROOT = _Path(__file__).resolve().parent.parent
MVTEC = ["vial", "fabric", "sheet_metal", "walnuts", "rice", "fruit_jelly", "wallplugs"]


def leaves(prefix, node, out):
    if isinstance(node, dict):
        for k, v in node.items():
            leaves(f"{prefix}/{k}", v, out)
    elif isinstance(node, (int, float)) and not isinstance(node, bool):
        out[prefix] = float(node)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=_Path, required=True)
    args = ap.parse_args()

    report = {"objects": {}, "note": "abs = |new-old|; rel = abs/max(|old|,1e-12)"}
    worst_all = (0.0, "")
    for obj in MVTEC:
        pub = json.loads((ROOT / "results" / f"shootout_{obj}_L3.json")
                         .read_text(encoding="utf-8"))
        new = json.loads((args.dir / f"shootout_{obj}_cstats.json")
                         .read_text(encoding="utf-8"))
        a, b = {}, {}
        leaves("", {"rules": {rn: {k: pub["rules"][rn][k]
                                   for k in ("threshold", "rows", "coverage")}
                    for rn in pub["rules"] if not rn.startswith("_")}}, a)
        leaves("", {"rules": {rn: {k: new["rules"][rn][k]
                                   for k in ("threshold", "rows", "coverage")}
                    for rn in new["rules"] if not rn.startswith("_")}}, b)
        shared = sorted(set(a) & set(b))
        diffs = []
        for k in shared:
            ad = abs(b[k] - a[k])
            rel = ad / max(abs(a[k]), 1e-12)
            diffs.append((ad, rel, k))
        diffs.sort(reverse=True)
        n_exact = sum(1 for ad, _, _ in diffs if ad == 0.0)
        worst_abs = diffs[0] if diffs else (0, 0, "-")
        worst_rel = max(diffs, key=lambda t: t[1]) if diffs else (0, 0, "-")
        report["objects"][obj] = {
            "n_shared_scalars": len(shared),
            "n_exact": n_exact,
            "worst_abs": {"value": worst_abs[0], "leaf": worst_abs[2]},
            "worst_rel": {"value": worst_rel[1], "leaf": worst_rel[2]},
            "n_abs_gt_0p01": sum(1 for ad, _, _ in diffs if ad > 0.01),
        }
        if worst_abs[0] > worst_all[0]:
            worst_all = (worst_abs[0], f"{obj}:{worst_abs[2]}")
        print(f"{obj:12s} paylasilan {len(shared):5d} skaler | tam-esit {n_exact:5d} | "
              f"maks |fark| {worst_abs[0]:.3e} ({worst_abs[2].split('/')[-2]}) | "
              f">0.01 olan {report['objects'][obj]['n_abs_gt_0p01']}")

    report["worst_abs_overall"] = {"value": worst_all[0], "leaf": worst_all[1]}
    dest = ROOT / "results" / "cstats" / "repro_check.json"
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"genel maks |fark|: {worst_all[0]:.3e} ({worst_all[1]})")
    print(f"-> {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
