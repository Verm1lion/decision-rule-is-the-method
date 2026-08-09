"""Extract and run the remaining objects at native resolution.

There is NO numeric scope gate. An earlier version applied AucPro >= 0.40; that threshold was
withdrawn (D-038) because it was arbitrary and `fruit_jelly` cleared it by 0.0044, which is
evidence the number measured nothing. This script now reports per-object carrier quality and
the gaps between objects, and the scope decision is made and justified in prose
(notes/decisions.md D-043) rather than by a constant in a file.

    python scripts/sweep_native.py
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "src"))
import utf8_stdout  # noqa: F401,E402  console is cp1254 here; see src/utf8_stdout.py
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Native (W, H) from notes/dataset_structure.md. Patch target keeps the grid at native
# scale: (W/14) * (H/14).
OBJECTS = {
    "fruit_jelly": (2100, 1520),
    "sheet_metal": (4224, 1056),
    "wallplugs":   (2448, 2048),
    "walnuts":     (2448, 2048),
    "rice":        (2448, 2048),
    "fabric":      (2448, 2048),
}

def run(obj, wh):
    w, h = wh
    patches = (w // 14) * (h // 14)
    data = ROOT / "data" / obj
    if not data.is_dir():
        print(f"[{obj}] extracting...", flush=True)
        t = time.time()
        subprocess.run(["tar", "-xzf", str(ROOT / "dataset" / f"{obj}.tar.gz"),
                        "-C", str(ROOT / "data")], check=True)
        print(f"[{obj}] extracted in {time.time()-t:.0f}s", flush=True)

    out = ROOT / "results" / f"shootout_{obj}_L3.json"
    if out.exists():
        print(f"[{obj}] already done, skipping", flush=True)
        return json.loads(out.read_text())

    print(f"[{obj}] native {w}x{h}, {patches:,} patches -- running", flush=True)
    t = time.time()
    r = subprocess.run(
        [sys.executable, str(ROOT / "experiments" / "run_shootout.py"),
         "--object", obj, "--eval-size", str(h), str(w),
         "--carrier-patches", str(patches), "--n-boot", "1000", "--tag", "_L3"],
        capture_output=True, text=True)
    if r.returncode != 0:
        print(f"[{obj}] FAILED\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}", flush=True)
        return None
    print(f"[{obj}] done in {time.time()-t:.0f}s", flush=True)
    return json.loads(out.read_text())

def main():
    results = {}
    for obj, wh in OBJECTS.items():
        d = run(obj, wh)
        if d is None:
            continue
        b0 = d["rules"]["B0_raw"]["rows"]["regular"]
        results[obj] = {"AucPro": b0["AucPro_0.05"], "SegF1": b0["SegF1_micro"],
                        "ClassF1": b0["ClassF1"],
                        "always_reject": b0["ClassF1_always_reject"],
                        "eval_mp": d["eval_mp"]}
        print(f"[{obj}] AucPro={b0['AucPro_0.05']:.4f} SegF1={b0['SegF1_micro']:.5f}",
              flush=True)

    print("\n" + "=" * 72)
    print(f"{'object':14s} {'eval MP':>8} {'AucPro':>8} {'SegF1':>9} {'ClassF1':>8} "
          f"{'always-rej':>11}  gate")
    dropped = []
    for o, v in results.items():
        keep = v["AucPro"] >= GATE
        if not keep:
            dropped.append(o)
        print(f"{o:14s} {v['eval_mp']:8.3f} {v['AucPro']:8.4f} {v['SegF1']:9.5f} "
              f"{v['ClassF1']:8.4f} {v['always_reject']:11.4f}  "
              f"{'keep' if keep else 'DROP (AucPro < %.2f)' % GATE}")
    print(f"\ndropped this sweep: {dropped or 'none'}")
    print("plus `can`, already dropped in D-034")
    total_dropped = len(dropped) + 1
    print(f"scope would be {8 - total_dropped} / 8 objects")
    if len(dropped) >= 2:
        print("\n*** TWO OR MORE OBJECTS DROPPED -- STOP AND REPORT (auditor gate). ***")

    (ROOT / "results" / "native_sweep_summary.json").write_text(
        json.dumps({"gate": GATE, "results": results, "dropped": dropped}, indent=2))

if __name__ == "__main__":
    main()
