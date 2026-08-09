"""Ordinal mini-anchor for the third carrier (checklist C4; audit R2.4).

The PatchCore anchor (scripts/run_anchor.py, Sec. 3.7) asked whether our harness
ranks objects the way the benchmark's own published numbers do. EXP-03 shipped no
such anchor, so a reviewer cannot tell whether the EfficientAD-S carrier is a sane
instance of its family. This script derives the same ORDINAL comparison from
artefacts that already exist -- no new run:

  ours      = per-object AucPro_0.05 under B0 on test_public's `regular` condition,
              native evaluation size (results/exp3/shootout_*_exp3_efficientad.json)
  published = the benchmark paper's EfficientAD AucPro_0.05 on TEST_priv at 256x256
              (results/mvtec_published_patchcore.json, Table 7 [VERIFIED-PDF])

Split, resolution and acquisition differ, so this is DESCRIPTIVE and gate-free by
construction (unlike the PatchCore anchor, whose 0.6 gate was pre-registered): the
Spearman coefficient is reported whatever it shows, as declared correlation
evidence only. Added after the Q1 audit; recorded under D-071's block.

    python scripts/exp3_anchor.py     -> results/exp3/anchor_ordinal.json
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "src"))
import utf8_stdout  # noqa: F401,E402
import json

import numpy as np
from scipy import stats as sstats

ROOT = _Path(__file__).resolve().parent.parent
RES = ROOT / "results"
MVTEC = ["vial", "fabric", "sheet_metal", "walnuts", "rice", "fruit_jelly", "wallplugs"]


def main() -> int:
    pub_all = json.loads((RES / "mvtec_published_patchcore.json")
                         .read_text(encoding="utf-8"))
    pub = {o: pub_all["aucpro_0.05"]["private"][o]["EfficientAD"] for o in MVTEC}

    ours = {}
    for o in MVTEC:
        art = json.loads((RES / "exp3" / f"shootout_{o}_exp3_efficientad.json")
                         .read_text(encoding="utf-8"))
        # x100: the published table is on the 0-100 scale, ours on 0-1.
        ours[o] = round(art["rules"]["B0_raw"]["rows"]["regular"]["AucPro_0.05"] * 100, 2)

    rho, p = sstats.spearmanr([ours[o] for o in MVTEC], [pub[o] for o in MVTEC])
    out = {
        "carrier": "efficientad_s_exp3",
        "comparison": "ours: test_public regular, native eval, B0 map (x100) vs "
                      "published: TEST_priv, 256x256 (Table 7). Ordinal only, "
                      "gate-free by construction (added post-audit; descriptive).",
        "n_objects": len(MVTEC),
        "ours": ours,
        "published": pub,
        "spearman": round(float(rho), 4),
        "p": round(float(p), 4),
        "level_mean_abs_diff": round(float(np.mean(
            [abs(ours[o] - pub[o]) for o in MVTEC])), 2),
    }
    dest = RES / "exp3" / "anchor_ordinal.json"
    dest.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"EfficientAD-S ordinal anchor: Spearman rho={out['spearman']} "
          f"(p={out['p']}, n={len(MVTEC)}); level mean|diff|={out['level_mean_abs_diff']}")
    print("ours     :", json.dumps(ours))
    print("published:", json.dumps(pub))
    print(f"-> {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
