"""C3 (D-071 item 3): statistics hardening as DECLARED SENSITIVITY.

From the --cstats per-scene records, three analyses the audit's statistician persona
asked for. None rewrites a published verdict (D-053/D-055): everything here is a
declared sensitivity reported alongside the published percentile intervals.

(a) Boundary cells (wallplugs B1/C2, rice B2; the intervals whose upper ends sit
    nearest zero): paired scene bootstrap of Delta = SegF1_micro(B0) - SegF1_micro(rule)
    on the regular and mixture axes, under percentile (published form), basic and BCa
    variants, at 1,000 (published) and 10,000 replicates. Seed 42.
(b) Family-level correction: bootstrap p-values (smoothed two-sided, (1+cnt)/(1+B))
    for all 7x3 rule-vs-B0 cells per axis at 10,000 replicates; Holm and
    Benjamini-Hochberg survival lists at alpha=0.05, against the published
    excludes-zero cells.
(c) Coverage uncertainty: scene-bootstrap percentile intervals on B0's
    achieved/nominal ratio at q=0.001 per condition (the K3 statistic), 1,000 reps.

    python scripts/cstats_c3_hardening.py  -> results/cstats/c3_hardening.json
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "src"))
import utf8_stdout  # noqa: F401,E402
import json

import numpy as np
from scipy.stats import norm

ROOT = _Path(__file__).resolve().parent.parent
CD = ROOT / "results" / "cstats"
MVTEC = ["vial", "fabric", "sheet_metal", "walnuts", "rice", "fruit_jelly", "wallplugs"]
RULES3 = ("B1_per_image_z", "B2_quantile_map", "C2_robust_conformal")
BOUNDARY = (("wallplugs", "B1_per_image_z"), ("wallplugs", "C2_robust_conformal"),
            ("rice", "B2_quantile_map"))
SEED = 42


def load(obj):
    return json.loads((CD / f"cstats_{obj}.json").read_text(encoding="utf-8"))


def arrays(cs, rn):
    """Per-condition (tp, fp, fn) int arrays in a fixed scene order."""
    sids = list(cs["rules"][rn]["per_scene"]["regular"].keys())
    out = {}
    for c, scn in cs["rules"][rn]["per_scene"].items():
        out[c] = tuple(np.array([scn[s][k] for s in sids], dtype=np.int64)
                       for k in ("tp", "fp", "fn"))
    return sids, out


def seg_mix(idx, conds_arrays, conditions):
    """SegF1_micro per resample row of idx, on regular and mixture axes (vectorised)."""
    def seg(c):
        tp, fp, fn = conds_arrays[c]
        TP = tp[idx].sum(axis=1); FP = fp[idx].sum(axis=1); FN = fn[idx].sum(axis=1)
        d = 2 * TP + FP + FN
        return np.where(d == 0, 1.0, 2 * TP / np.where(d == 0, 1, d))
    reg = seg("regular")
    shifted = [c for c in conditions if c != "regular"]
    if not shifted:
        return reg, reg
    mix = 0.5 * reg + 0.5 * np.mean([seg(c) for c in shifted], axis=0)
    return reg, mix


def delta_samples(cs, rn, n_boot, rng):
    """Paired bootstrap Delta = SegF1(B0) - SegF1(rule) on both axes + point estimates."""
    sids, a_b0 = arrays(cs, "B0_raw")
    _, a_r = arrays(cs, rn)
    conds = cs["conditions"]
    n = len(sids)
    idx = rng.integers(0, n, size=(n_boot, n))
    full = np.arange(n)[None, :]
    d = {}
    for axis_i, axis in enumerate(("regular", "mixture")):
        b0 = seg_mix(idx, a_b0, conds)[axis_i]
        rr = seg_mix(idx, a_r, conds)[axis_i]
        b0p = seg_mix(full, a_b0, conds)[axis_i][0]
        rrp = seg_mix(full, a_r, conds)[axis_i][0]
        d[axis] = {"boot": b0 - rr, "point": float(b0p - rrp)}
    return sids, d


def jackknife_points(cs, rn, axis_i):
    sids, a_b0 = arrays(cs, "B0_raw")
    _, a_r = arrays(cs, rn)
    conds = cs["conditions"]
    n = len(sids)
    rows = np.stack([np.delete(np.arange(n), i) for i in range(n)])
    b0 = seg_mix(rows, a_b0, conds)[axis_i]
    rr = seg_mix(rows, a_r, conds)[axis_i]
    return b0 - rr


def ci_percentile(boot):
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return [float(lo), float(hi)]


def ci_basic(boot, point):
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return [float(2 * point - hi), float(2 * point - lo)]


def ci_bca(boot, point, jack):
    z0 = norm.ppf(np.clip(np.mean(boot < point), 1e-9, 1 - 1e-9))
    jm = jack.mean()
    num = np.sum((jm - jack) ** 3)
    den = 6.0 * (np.sum((jm - jack) ** 2) ** 1.5)
    a = 0.0 if den == 0 else num / den
    out = []
    for zq in (norm.ppf(0.025), norm.ppf(0.975)):
        adj = z0 + (z0 + zq) / (1 - a * (z0 + zq))
        out.append(float(np.quantile(boot, float(np.clip(norm.cdf(adj), 0, 1)))))
    return out


def p_boot(boot):
    B = boot.size
    return float(2 * min((1 + np.sum(boot <= 0)) / (1 + B),
                         (1 + np.sum(boot >= 0)) / (1 + B)))


def holm(cells, alpha=0.05):
    m = len(cells)
    order = sorted(cells, key=lambda c: c["p_boot"])
    survivors, alive = [], True
    for i, c in enumerate(order):
        alive = alive and c["p_boot"] <= alpha / (m - i)
        if alive:
            survivors.append(f'{c["object"]}/{c["rule"]}')
    return survivors


def bh(cells, alpha=0.05):
    m = len(cells)
    order = sorted(cells, key=lambda c: c["p_boot"])
    kmax = 0
    for i, c in enumerate(order, 1):
        if c["p_boot"] <= alpha * i / m:
            kmax = i
    return [f'{c["object"]}/{c["rule"]}' for c in order[:kmax]]


def main() -> int:
    missing = [o for o in MVTEC if not (CD / f"cstats_{o}.json").exists()]
    objs = [o for o in MVTEC if o not in missing]
    out = {"declared_in": "notes/decisions.md D-071 item 3 (sensitivity only; "
                          "published verdicts unchanged)", "seed": SEED}
    if missing:
        out["missing_objects"] = missing

    # (a) boundary cells, three variants, two replicate counts
    bc = {}
    for obj, rn in BOUNDARY:
        if obj in missing:
            continue
        cs = load(obj)
        rec = {}
        for n_boot in (1000, 10000):
            rng = np.random.default_rng(SEED)
            _, d = delta_samples(cs, rn, n_boot, rng)
            for axis_i, axis in enumerate(("regular", "mixture")):
                boot, point = d[axis]["boot"], d[axis]["point"]
                jack = jackknife_points(cs, rn, axis_i)
                rec[f"{axis}_B{n_boot}"] = {
                    "point": point,
                    "percentile": ci_percentile(boot),
                    "basic": ci_basic(boot, point),
                    "bca": ci_bca(boot, point, jack),
                }
        bc[f"{obj}/{rn}"] = rec
    out["boundary_cells"] = bc

    # (b) family correction at 10k
    fam = {}
    for axis_i, axis in enumerate(("regular", "mixture")):
        cells = []
        for obj in objs:
            cs = load(obj)
            rng = np.random.default_rng(SEED)
            for rn in RULES3:
                _, d = delta_samples(cs, rn, 10000, rng)
                boot, point = d[axis]["boot"], d[axis]["point"]
                lo, hi = np.quantile(boot, [0.025, 0.975])
                cells.append({
                    "object": obj, "rule": rn, "point": point,
                    "p_boot": p_boot(boot),
                    "percentile_excludes_zero": bool(lo > 0 or hi < 0),
                })
        fam[axis] = {"cells": cells,
                     "n_uncorrected": sum(c["percentile_excludes_zero"] for c in cells),
                     "holm_survivors": holm(cells),
                     "bh_survivors": bh(cells)}
    out["family_correction"] = fam

    # (c) coverage-ratio CIs: B0, q=0.001, per condition, scene bootstrap
    cov = {}
    for obj in objs:
        cs = load(obj)
        r = cs["rules"]["B0_raw"]
        rates_q = r["per_scene_rates"].get("0.001", {})
        rng = np.random.default_rng(SEED)
        cov[obj] = {}
        for c, by_sid in rates_q.items():
            vals = np.array(list(by_sid.values()), dtype=float)
            if vals.size == 0:
                continue
            idx = rng.integers(0, vals.size, size=(1000, vals.size))
            means = vals[idx].mean(axis=1) / 0.001
            cov[obj][c] = {"ratio": float(vals.mean() / 0.001),
                           "lo": float(np.quantile(means, 0.025)),
                           "hi": float(np.quantile(means, 0.975))}
    out["coverage_ratio_ci_b0_q001"] = cov

    CD.joinpath("c3_hardening.json").write_text(json.dumps(out, indent=1),
                                                encoding="utf-8")
    print(f"[c3] nesne: {len(objs)}/7" + (f" (eksik: {missing})" if missing else ""))
    for cell, rec in bc.items():
        r = rec["mixture_B10000"]
        print(f"  sinir {cell}: point {r['point']:+.4f}  perc [{r['percentile'][0]:+.4f},"
              f"{r['percentile'][1]:+.4f}]  bca [{r['bca'][0]:+.4f},{r['bca'][1]:+.4f}]")
    for axis in ("regular", "mixture"):
        f = fam[axis]
        print(f"  aile[{axis}]: duzeltmesiz {f['n_uncorrected']}/{len(f['cells'])}  "
              f"Holm {len(f['holm_survivors'])}  BH {len(f['bh_survivors'])}")
    print("-> results/cstats/c3_hardening.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
