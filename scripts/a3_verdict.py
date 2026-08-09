"""Evaluate the A-3 confusion-count runs: does the threshold actually accept good images?

D-057(b). On five objects the trivial-line equality does not identify the confusion table
(scripts/trivial_line_identifiability.py), so the behavioural sentence -- "the threshold
never accepts a single good image" -- had to be measured. run_shootout now stores the
image-level counts; these runs are the measurement.

Two outputs:
  1. The behavioural verdict per object x condition for B0: n_good_accepted, and whether
     the ClassF1 == 2p/(1+p) equality co-occurs with reject-everything behaviour or not.
  2. A reproducibility check: the re-runs duplicate the L3 artefacts except for the new
     count fields, so every shared scalar must agree. A drift here is a harness bug, not
     an A-3 result.

    python scripts/a3_verdict.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import utf8_stdout  # noqa: F401,E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"

OBJECTS = ["can", "fruit_jelly", "vial", "wallplugs", "walnuts"]
RULES = ["B0_raw", "B1_per_image_z", "B2_quantile_map", "C2_robust_conformal"]
SHORT = {"B0_raw": "B0", "B1_per_image_z": "B1", "B2_quantile_map": "B2",
         "C2_robust_conformal": "C2"}
TOL = 5e-4          # ClassF1 "equals" the trivial line at display precision, as tab_scope


def main() -> int:
    ident = json.loads((RES / "trivial_line_identifiability.json").read_text())["objects"]
    verdicts, repro_bad = {}, []

    print("=" * 86)
    print("A-3 BEHAVIOURAL VERDICT -- image-level confusion counts, native, test_public")
    print("=" * 86)

    for obj in OBJECTS:
        p = RES / "a3" / f"shootout_{obj}a3counts.json"
        if not p.exists():
            print(f"\n{obj:12s} MISSING")
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        old = json.loads((RES / f"shootout_{obj}_L3.json").read_text(encoding="utf-8"))

        # ---------------------------------------------------------- reproducibility check
        n_cmp = n_diff = 0
        for rn in d["rules"]:
            if rn == "_selfcheck" or rn not in old["rules"]:
                continue
            for c, row in d["rules"][rn].get("rows", {}).items():
                for k, v in row.items():
                    if k not in old["rules"][rn]["rows"].get(c, {}):
                        continue          # new count fields have no counterpart
                    n_cmp += 1
                    ov = old["rules"][rn]["rows"][c][k]
                    if isinstance(v, float) and abs(v - ov) > 1e-9:
                        n_diff += 1
                        repro_bad.append(f"{obj}/{rn}/{c}/{k}: {ov} -> {v}")
        # ------------------------------------------------------------- behavioural verdict
        print(f"\n{obj:12s} (identifiable: {ident[obj]['identifiable']}; "
              f"repro: {n_cmp - n_diff}/{n_cmp} shared scalars agree)")
        obj_v = {"repro_shared": n_cmp, "repro_diff": n_diff, "rules": {}}
        for rn in RULES:
            rows = d["rules"].get(rn, {}).get("rows", {})
            cells, always_reject, at_line_not_reject = [], True, []
            for c, row in sorted(rows.items()):
                tn, fn = row.get("n_good_accepted"), row.get("n_anomalous_missed")
                if tn is None:
                    continue
                at_line = abs(row["ClassF1"] - row["ClassF1_always_reject"]) < TOL
                cells.append(f"{c[:5]}:{tn}g/{fn}m")
                if tn > 0:
                    always_reject = False
                    if at_line:
                        at_line_not_reject.append((c, tn, fn))
            flag = ("accepts NO good image, all conditions" if always_reject
                    else "ACCEPTS good images")
            print(f"   {SHORT[rn]:3s} {flag:34s} {' '.join(cells)}")
            for c, tn, fn in at_line_not_reject:
                print(f"       ** {c}: ClassF1 == trivial WHILE accepting {tn} good, "
                      f"missing {fn} -- the A-3 counter-example realised in data")
            obj_v["rules"][SHORT[rn]] = {
                "always_reject_all_conditions": always_reject,
                "at_line_but_accepting": [
                    {"condition": c, "n_good_accepted": tn, "n_anomalous_missed": fn}
                    for c, tn, fn in at_line_not_reject],
                "per_condition": {c: {"n_good_accepted": r.get("n_good_accepted"),
                                      "n_anomalous_missed": r.get("n_anomalous_missed"),
                                      "ClassF1": r.get("ClassF1"),
                                      "trivial": r.get("ClassF1_always_reject")}
                                  for c, r in rows.items()},
            }
        verdicts[obj] = obj_v

    print("\n" + "=" * 86)
    b0_reject = [o for o, v in verdicts.items()
                 if v["rules"].get("B0", {}).get("always_reject_all_conditions")]
    print(f"B0 rejects everything on {len(b0_reject)}/{len(verdicts)} measured objects: "
          f"{', '.join(b0_reject) or '-'}")
    if repro_bad:
        print(f"\nREPRODUCIBILITY: {len(repro_bad)} shared scalars DIFFER from L3 -- "
              "harness bug, investigate before using these runs:")
        for b in repro_bad[:10]:
            print("   " + b)
    else:
        print("Reproducibility: every shared scalar agrees with the L3 artefacts.")

    out = RES / "a3_verdict.json"
    out.write_text(json.dumps({"objects": verdicts,
                               "repro_differences": repro_bad}, indent=2),
                   encoding="utf-8")
    print(f"\nwrote {out.relative_to(ROOT)}")
    return 1 if repro_bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
