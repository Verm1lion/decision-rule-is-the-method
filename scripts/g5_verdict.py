"""G5: apply the D-081 pre-registered reading rules to the two server entries.

Usage (after the leaderboard shows both entries):
    python scripts/fetch_leaderboard.py            # refresh the snapshot first
    python scripts/g5_verdict.py results/leaderboard_snapshot_<date>.json

Everything here is mechanical: the expectation set comes from results/g5_tiers.json
(frozen with D-081), the entries are located by their exact method names, and the
branch is selected by the D-081 rule with no judgement at read time:
    no results found        -> D
    E1 false                -> C
    both E3 deltas > 0      -> A
    otherwise               -> B
Output: results/g5_verdict.json + a console summary. The manuscript sentences for
each branch are frozen in q1gate/drafts/g5_branches.md.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import utf8_stdout  # noqa: F401,E402  console is cp1254 here

# Exact method names as registered on the server (D-081; g5_upload_talimat.md).
NAME_C2 = "PatchMem-DINOv2 + robust conformal"
NAME_B0 = "PatchMem-DINOv2 + mu+3sigma"

# objScores index order on the server, from the dataset paper's object order used
# throughout the snapshot (verified against our own snapshot fields at D-081 time:
# the 8-vector aligns with the alphabetical object list below).
OBJ_ORDER = ["can", "fabric", "fruit_jelly", "rice", "sheet_metal", "vial",
             "wallplugs", "walnuts"]

# D-081 expectation set: (metric, object) cells where C2 > B0 is pre-registered.
E1_CELL = ("SegF1Mixed", "rice")            # Holm survivor: the confirmatory cell
E2_CELLS = [("SegF1Mixed", "sheet_metal"),  # BH survivor
            ("SegF1Mixed", "wallplugs"),    # scene-bootstrap CI excludes zero
            ("SegF1", "rice"),
            ("SegF1", "wallplugs")]


def obj_score(entry: dict, metric: str, obj: str) -> float:
    return float(entry[metric]["objScores"][OBJ_ORDER.index(obj)])


def main() -> int:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    snap = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))

    ours = {e["methodName"]: e for e in snap
            if e.get("methodName") in (NAME_C2, NAME_B0)}
    out = {"declared_in": "notes/decisions.md D-081 (frozen before upload)",
           "snapshot": sys.argv[1], "entries_found": sorted(ours)}

    if len(ours) < 2:
        out["branch"] = "D"
        out["note"] = ("both entries not on the board yet; Branch D: the manuscript "
                       "does not wait (D-081 timing rule)")
    else:
        c2, b0 = ours[NAME_C2], ours[NAME_B0]

        e1_val = obj_score(c2, *E1_CELL) - obj_score(b0, *E1_CELL)
        e1 = e1_val > 0  # strict; a tie at printed precision counts as NOT transferred
        e2 = []
        for metric, obj in E2_CELLS:
            d = obj_score(c2, metric, obj) - obj_score(b0, metric, obj)
            e2.append({"metric": metric, "object": obj,
                       "delta_c2_minus_b0": round(d, 4), "transferred": d > 0})
        e3 = {m: round(c2[m]["avgScore"] - b0[m]["avgScore"], 4)
              for m in ("SegF1", "SegF1Mixed")}
        # E4: context only, never a claim.
        def rank_of(entry, metric):
            col = sorted((x[metric]["avgScore"] for x in snap), reverse=True)
            return sum(1 for v in col if v > entry[metric]["avgScore"]) + 1
        e4 = {name: {m: rank_of(e, m) for m in ("SegF1", "SegF1Mixed")}
              for name, e in (("C2", c2), ("B0", b0))}

        out.update({
            "E1": {"cell": E1_CELL, "delta_c2_minus_b0": round(e1_val, 4),
                   "transferred": e1},
            "E2": e2, "E2_count": f"{sum(x['transferred'] for x in e2)}/4",
            "E3_macro_deltas": e3,
            "E3_published_interval": [-0.003, 0.061],
            "E4_ranks_context_only": e4,
        })
        if not e1:
            out["branch"] = "C"
        elif all(v > 0 for v in e3.values()):
            out["branch"] = "A"
        else:
            out["branch"] = "B"

    Path(ROOT / "results" / "g5_verdict.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8")
    print(f"[g5] branch = {out['branch']}")
    for k in ("E1", "E2_count", "E3_macro_deltas", "E4_ranks_context_only", "note"):
        if k in out:
            print(f"  {k}: {json.dumps(out[k])}")
    print("  metin: q1gate/drafts/g5_branches.md -> Branch", out["branch"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
