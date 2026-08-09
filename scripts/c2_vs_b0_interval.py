"""The paired interval Sec. 5.3 admitted it never computed (checklist D10).

Sec. 5.3's headline is that C2 is the highest-SegF1 rule on the mixture macro-average
(0.266 vs B0's 0.236) while failing its own calibration target -- and the text then
concedes the margin was never given an interval. The per-scene artefacts (D-071)
make it computable: a paired scene bootstrap where, per replicate, every object's
scenes are resampled, each object's equal-weight mixture SegF1_micro is computed for
C2 and for B0 on the SAME resample, the seven objects are macro-averaged, and the
difference is taken. 10,000 replicates, seed 42, percentile interval (the paper's
declared form) -- reported as a declared sensitivity under D-071 item 3.

    python scripts/c2_vs_b0_interval.py -> results/cstats/c2_vs_b0_macro.json
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "src"))
import utf8_stdout  # noqa: F401,E402
import json

import numpy as np

ROOT = _Path(__file__).resolve().parent.parent
CD = ROOT / "results" / "cstats"
MVTEC = ["vial", "fabric", "sheet_metal", "walnuts", "rice", "fruit_jelly", "wallplugs"]
N_BOOT = 10000
SEED = 42


def arrays(cs, rn):
    sids = list(cs["rules"][rn]["per_scene"]["regular"].keys())
    out = {}
    for c, scn in cs["rules"][rn]["per_scene"].items():
        out[c] = tuple(np.array([scn[s][k] for s in sids], dtype=np.int64)
                       for k in ("tp", "fp", "fn"))
    return sids, out


def mixture(idx, conds_arrays, conditions):
    def seg(c):
        tp, fp, fn = conds_arrays[c]
        TP = tp[idx].sum(axis=1); FP = fp[idx].sum(axis=1); FN = fn[idx].sum(axis=1)
        d = 2 * TP + FP + FN
        return np.where(d == 0, 1.0, 2 * TP / np.where(d == 0, 1, d))
    reg = seg("regular")
    shifted = [c for c in conditions if c != "regular"]
    if not shifted:
        return reg
    return 0.5 * reg + 0.5 * np.mean([seg(c) for c in shifted], axis=0)


def main() -> int:
    rng = np.random.default_rng(SEED)
    per_obj = {}
    for obj in MVTEC:
        cs = json.loads((CD / f"cstats_{obj}.json").read_text(encoding="utf-8"))
        sids, a_b0 = arrays(cs, "B0_raw")
        _, a_c2 = arrays(cs, "C2_robust_conformal")
        n = len(sids)
        idx = rng.integers(0, n, size=(N_BOOT, n))
        full = np.arange(n)[None, :]
        per_obj[obj] = {
            "b0": mixture(idx, a_b0, cs["conditions"]),
            "c2": mixture(idx, a_c2, cs["conditions"]),
            "b0_point": float(mixture(full, a_b0, cs["conditions"])[0]),
            "c2_point": float(mixture(full, a_c2, cs["conditions"])[0]),
        }

    macro_b0 = np.mean([per_obj[o]["b0"] for o in MVTEC], axis=0)
    macro_c2 = np.mean([per_obj[o]["c2"] for o in MVTEC], axis=0)
    d = macro_c2 - macro_b0
    point = (np.mean([per_obj[o]["c2_point"] for o in MVTEC])
             - np.mean([per_obj[o]["b0_point"] for o in MVTEC]))
    lo, hi = np.quantile(d, [0.025, 0.975])
    out = {
        "definition": "macro mean over 7 objects of the equal-weight mixture "
                      "SegF1_micro; paired scene bootstrap, 10,000 replicates, "
                      "seed 42, percentile interval; from results/cstats per-scene "
                      "artefacts (D-071 item 3, declared sensitivity)",
        "b0_macro_point": round(float(np.mean(
            [per_obj[o]["b0_point"] for o in MVTEC])), 4),
        "c2_macro_point": round(float(np.mean(
            [per_obj[o]["c2_point"] for o in MVTEC])), 4),
        "delta_point": round(float(point), 4),
        "delta_lo": round(float(lo), 4),
        "delta_hi": round(float(hi), 4),
        "excludes_zero": bool(lo > 0 or hi < 0),
    }
    CD.joinpath("c2_vs_b0_macro.json").write_text(json.dumps(out, indent=1),
                                                  encoding="utf-8")
    print(f"C2-B0 mixture macro: {out['delta_point']:+.4f} "
          f"[{out['delta_lo']:+.4f}, {out['delta_hi']:+.4f}] "
          f"({'sifiri disliyor' if out['excludes_zero'] else 'sifiri iceriyor'}); "
          f"noktalar C2 {out['c2_macro_point']:.3f} / B0 {out['b0_macro_point']:.3f}")
    print("-> results/cstats/c2_vs_b0_macro.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
