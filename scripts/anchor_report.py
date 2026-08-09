"""Score the harness anchor against its pre-registered bars.

D-052 set the anchor on EfficientAD; D-055(e) swapped the carrier to PatchCore with the
auditor's approval, because EfficientAD needs a distilled teacher and 70,000 training
iterations per object. The bars carried over unchanged except one, which the auditor
replaced because it could not fail:

  ordinal   (GATE)     Spearman >= 0.60, our per-object AucPro_0.05 (PatchCore, 256^2,
                       test_public, regular condition) against MVTec's published PatchCore
                       column of Table 7 (TEST_priv), n = 8.
  signature (GATE)     our PatchCore's SegF1/AucPro ratio must be lowest or second-lowest
                       among the carrier/rule combinations we have measured at 256^2. The
                       published PatchCore loses 7.8x from AucPro to SegF1; that
                       transformation loss is the fingerprint the dataset paper itself
                       points at when it calls PatchCore "2nd on AU-PRO, last on SegF1".
  level     (reported) mean absolute per-object AucPro difference. Not a gate: the splits
                       differ and no numeric equality was ever expected.

  DROPPED by the auditor: "agreement on the always-reject set, >= 6/8". The published
  PatchCore is below the trivial line in 16 of 16 Table 12 cells and ours is too, so the
  bar passes automatically. A gate that cannot fail is worse than no gate.

Reported whatever it shows (D-053), and labelled weak evidence: Spearman >= 0.60 at n = 8
is not significant (p ~ 0.06-0.12), so a pass raises no claim, and a fail raises a flag.

    python scripts/anchor_report.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import utf8_stdout  # noqa: F401,E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"

OBJECTS = ["can", "fabric", "fruit_jelly", "rice", "sheet_metal", "vial",
           "wallplugs", "walnuts"]
RULES = ["B0_raw", "B1_per_image_z", "B2_quantile_map", "C2_robust_conformal"]
SHORT = {"B0_raw": "B0", "B1_per_image_z": "B1", "B2_quantile_map": "B2",
         "C2_robust_conformal": "C2"}

SPEARMAN_GATE = 0.60


def anchor_unit(obj: str) -> dict:
    p = RES / "anchor" / f"shootout_{obj}anchor256_patchcore_wrn50.json"
    return json.loads(p.read_text(encoding="utf-8"))


def ws1_unit(obj: str, car: str) -> dict | None:
    p = RES / "ws1" / f"shootout_{obj}_256sq_{car}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def ratio(d: dict, rule: str) -> tuple[float, float, float] | None:
    """(SegF1, AucPro, SegF1/AucPro) averaged over conditions, for one rule."""
    rows = d["rules"].get(rule, {}).get("rows")
    if not rows:
        return None
    seg = sum(r["SegF1_micro"] for r in rows.values()) / len(rows)
    auc = sum(r["AucPro_0.05"] for r in rows.values()) / len(rows)
    return (seg, auc, seg / auc if auc > 1e-12 else float("nan"))


def main() -> int:
    pub = json.loads((RES / "mvtec_published_patchcore.json").read_text(encoding="utf-8"))
    pub_auc = {o: pub["aucpro_0.05"]["private"][o]["PatchCore"] for o in OBJECTS}

    print("=" * 78)
    print("HARNESS ANCHOR -- PatchCore-WRN50, 8 objects, 256x256")
    print("bars pre-registered in D-052/D-055; weak evidence by construction")
    print("=" * 78)

    # ---------------------------------------------------------------- ordinal gate
    ours, theirs = [], []
    print(f"\n-- ordinal gate: Spearman >= {SPEARMAN_GATE}")
    print(f"   {'object':13s}{'ours (pub)':>12s}{'MVTec (priv)':>14s}")
    for o in OBJECTS:
        d = anchor_unit(o)
        a = d["rules"]["B0_raw"]["rows"]["regular"]["AucPro_0.05"] * 100
        ours.append(a)
        theirs.append(pub_auc[o])
        print(f"   {o:13s}{a:12.1f}{pub_auc[o]:14.1f}")
    rho = float(stats.spearmanr(ours, theirs).statistic)
    p_rho = float(stats.spearmanr(ours, theirs).pvalue)
    ordinal_pass = rho >= SPEARMAN_GATE
    print(f"\n   Spearman rho = {rho:+.3f}  (p = {p_rho:.3f}, n = 8)  -> "
          f"{'PASS' if ordinal_pass else 'FAIL'}")

    # ------------------------------------------------------------- signature gate
    print("\n-- signature gate: our PatchCore's SegF1/AucPro lowest or second-lowest")
    combos = {}
    for rule in RULES:
        vals = [ratio(anchor_unit(o), rule) for o in OBJECTS]
        vals = [v for v in vals if v]
        seg = sum(v[0] for v in vals) / len(vals)
        auc = sum(v[1] for v in vals) / len(vals)
        combos[f"PatchCore {SHORT[rule]}"] = seg / auc
    # The other carriers we measured at the same 256^2 rung (WS-1, three objects).
    for car, label in (("padim", "PaDiM"), ("patchcore_wrn50", "PatchCore(WS-1)")):
        for rule in RULES:
            vals = [ratio(u, rule) for o in ("vial", "sheet_metal", "wallplugs")
                    if (u := ws1_unit(o, car))]
            vals = [v for v in vals if v]
            if not vals:
                continue
            seg = sum(v[0] for v in vals) / len(vals)
            auc = sum(v[1] for v in vals) / len(vals)
            combos[f"{label} {SHORT[rule]}"] = seg / auc

    order = sorted(combos, key=lambda k: combos[k])
    for i, k in enumerate(order):
        mark = "  <-- ours" if k == "PatchCore B0" else ""
        print(f"   {i + 1:2d}. {k:22s} {combos[k]:.4f}{mark}")
    rank = order.index("PatchCore B0") + 1
    sig_pass = rank <= 2
    print(f"\n   our PatchCore B0 ranks {rank} of {len(order)} -> "
          f"{'PASS' if sig_pass else 'FAIL'}")

    # Ambiguity in the bar, disclosed rather than resolved in our favour. "among the
    # rule/carrier combinations we measured" plainly means the cross-product, and that is
    # what the verdict above uses. But the published number the signature comes from is
    # produced with the benchmark's own mu+3sigma rule, so a B0-only comparison is also a
    # defensible reading -- and it is the one under which we pass. Auditor rules.
    b0 = {k: v for k, v in combos.items() if k.endswith(" B0")}
    b0_order = sorted(b0, key=lambda k: b0[k])
    b0_rank = b0_order.index("PatchCore B0") + 1
    print(f"   [sensitivity] B0-only (like-for-like with the published rule): "
          f"rank {b0_rank} of {len(b0_order)} -> "
          f"{'pass' if b0_rank <= 2 else 'fail'}")
    print(f"                 {', '.join(f'{k}={b0[k]:.3f}' for k in b0_order)}")
    print(f"   published PatchCore ratio for reference: "
          f"{sum(pub['segf1']['private'][o]['PatchCore'] for o in OBJECTS) / sum(pub_auc.values()):.3f}")

    # -------------------------------------------------------------- level, reported
    diffs = [abs(a - b) for a, b in zip(ours, theirs)]
    mad = sum(diffs) / len(diffs)
    print(f"\n-- level (reported, not a gate)")
    print(f"   mean |our AucPro - published AucPro| = {mad:.1f} points")
    print("   splits and thresholds both differ; no pass/fail attaches to this")

    verdict = "PASS" if (ordinal_pass and sig_pass) else "FAIL"
    print(f"\n{'=' * 78}\nANCHOR: {verdict}"
          f"   (ordinal {'pass' if ordinal_pass else 'fail'}, "
          f"signature {'pass' if sig_pass else 'fail'})")
    if verdict == "FAIL":
        print("  -> D-053: we write that our harness could not be reconciled with a")
        print("     published baseline, and draw no conclusion from this run.")
    else:
        print("  -> weak evidence only. Spearman at n=8 is not significant; this raises")
        print("     no claim, it only fails to raise a flag.")
    print("=" * 78)

    out = {
        "carrier": "patchcore_wrn50", "resolution": "256x256", "n_objects": len(OBJECTS),
        "ordinal": {"spearman": round(rho, 4), "p": round(p_rho, 4),
                    "gate": SPEARMAN_GATE, "pass": ordinal_pass,
                    "ours": dict(zip(OBJECTS, [round(x, 2) for x in ours])),
                    "published": pub_auc},
        "signature": {"ratios": {k: round(v, 4) for k, v in combos.items()},
                      "our_rank": rank, "n_combos": len(order), "pass": sig_pass,
                      "sensitivity_b0_only": {"rank": b0_rank, "n": len(b0_order),
                                              "pass": b0_rank <= 2}},
        "level_mean_abs_diff": round(mad, 2),
        "verdict": verdict,
        "note": "weak evidence by construction (D-053); reported whatever it shows",
    }
    p = RES / "anchor_verdict.json"
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nwrote {p.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
