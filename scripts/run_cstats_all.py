"""Drive the D-071 C-block measurement pack over the seven in-scope objects.

Config is read FROM each object's published L3 artefact (the A-3 rule: eval size and
carrier patch budget come from the artefact, never from defaults), seed 42, local
4060. Resume-aware: an object whose cstats file already exists is skipped, so the
driver can be re-launched after any interruption.

    python scripts/run_cstats_all.py
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "src"))
import utf8_stdout  # noqa: F401,E402
import json
import subprocess
import sys
import time

ROOT = _Path(__file__).resolve().parent.parent
RES = ROOT / "results"
CDIR = RES / "cstats"
MVTEC = ["vial", "fabric", "sheet_metal", "walnuts", "rice", "fruit_jelly", "wallplugs"]


def main() -> int:
    CDIR.mkdir(exist_ok=True)
    # vial first (fastest fit -> earliest end-to-end validation), then by L3 fit time.
    cfgs = {}
    for o in MVTEC:
        art = json.loads((RES / f"shootout_{o}_L3.json").read_text(encoding="utf-8"))
        cfgs[o] = {
            "eval": art["eval_size"],
            "patches": art["carrier"]["patches_per_image"],
            "fit_s": art["carrier"].get("fit_seconds", 1e9),
        }
    order = ["vial"] + sorted((o for o in MVTEC if o != "vial"),
                              key=lambda o: cfgs[o]["fit_s"])

    t00 = time.time()
    failed = []
    for i, obj in enumerate(order, 1):
        if (CDIR / f"cstats_{obj}.json").exists():
            print(f"[{i}/7] {obj}: cstats mevcut, atlaniyor (resume)")
            continue
        c = cfgs[obj]
        cmd = [sys.executable, str(ROOT / "experiments" / "run_shootout.py"),
               "--object", obj,
               "--eval-size", str(c["eval"][0]), str(c["eval"][1]),
               "--carrier-patches", str(c["patches"]),
               "--cstats", "--tag", "_cstats"]
        log = CDIR / f"run_{obj}.log"
        print(f"[{i}/7] {obj}: basladi (eval={c['eval']}, patches={c['patches']}) "
              f"-> {log.name}", flush=True)
        t0 = time.time()
        with log.open("w", encoding="utf-8") as lf:
            rc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT,
                                cwd=str(ROOT)).returncode
        dt = time.time() - t0
        if rc == 0 and (CDIR / f"cstats_{obj}.json").exists():
            print(f"[{i}/7] {obj}: BITTI ({dt/60:.1f} dk)", flush=True)
        else:
            # D-071 crash rule: report and continue; no silent drops.
            failed.append(obj)
            print(f"[{i}/7] {obj}: HATA rc={rc} ({dt/60:.1f} dk) -- log: {log}",
                  flush=True)

    print(f"\ntoplam {(time.time()-t00)/60:.1f} dk; basarisiz: {failed or 'yok'}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
