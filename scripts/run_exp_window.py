"""D-061 method window, LOCAL runner: 11 objects x (published rules + EXP rules).

Restart-safe by design (Mert: "pc'yi kapatinca bile tekrar actigimda kaldigim yerden
devam etsin"): each unit writes results/exp_window/shootout_<obj>_expw.json only when it
FINISHES, and this runner skips any unit whose output already exists and parses. A unit
interrupted by shutdown leaves no file (or a corrupt one, which is set aside as
.corrupt and re-run). So: run this script again after any reboot and it continues.

Configs are read from the published artefacts (L3 for MVTec, ws2_native for VisA),
never retyped -- the A-3 relaunch rule.

    python scripts/run_exp_window.py           # or double-click run_exp_window.bat
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "src"))
import utf8_stdout  # noqa: F401,E402  console is cp1254 here
import datetime
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = _Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "exp_window"
MVTEC = ["vial", "fabric", "sheet_metal", "walnuts", "rice", "fruit_jelly", "wallplugs"]
VISA = ["visa_pcb1", "visa_candle", "visa_cashew", "visa_macaroni1"]


def published_cfg(obj: str) -> dict:
    ref = (ROOT / "results" / f"shootout_{obj}_L3.json" if obj in MVTEC
           else ROOT / "results" / "ws2" / f"shootout_{obj}ws2_native.json")
    d = json.loads(ref.read_text("utf-8"))
    ch, cw = d["carrier"]["input"]
    return {"eval": d["eval_size"], "patches": (ch // 14) * (cw // 14)}


def log(msg: str):
    line = f"[{datetime.datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    with (OUT / "run.log").open("a", encoding="utf-8") as f:
        f.write(line + "\n")


# ---- status.json: persists per-unit durations across restarts and carries the ETA.
# Duration scales ~ with evaluated megapixels, so the estimate is MP-weighted: after the
# first finished unit the rate (min/MP) is known and every remaining unit gets
# expected_min = rate * its MP. Approximation (image counts differ per object), declared.
def load_status() -> dict:
    p = OUT / "status.json"
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"durations_min": {}}


def save_status(st: dict):
    st["updated_at"] = f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}"
    (OUT / "status.json").write_text(json.dumps(st, indent=2), encoding="utf-8")


def eta_line(st: dict, units: list[str], mp: dict) -> str:
    dur = st.get("durations_min", {})
    known = [o for o in dur if o in mp]
    remaining = [o for o in units
                 if not (OUT / f"shootout_{o}_expw.json").exists()]
    if not known:
        return (f"kalan {len(remaining)} birim; ilk birim bitince sure tahmini "
                f"baslar (toplam ~{sum(mp[o] for o in remaining):.1f} MP)")
    rate = sum(dur[o] for o in known) / max(sum(mp[o] for o in known), 1e-9)
    left_min = rate * sum(mp[o] for o in remaining)
    eta = datetime.datetime.now() + datetime.timedelta(minutes=left_min)
    return (f"kalan {len(remaining)} birim ~{left_min:.0f} dk "
            f"(tahmini bitis {eta:%H:%M}, {rate:.1f} dk/MP uzerinden)")


def unit_done(dest: Path) -> bool:
    """A unit counts as done only if its JSON parses and carries the exp flag."""
    if not dest.exists():
        return False
    try:
        d = json.loads(dest.read_text(encoding="utf-8"))
        if d.get("exp_rules") and "B2c_scalar" in d.get("rules", {}):
            return True
        reason = "exp_rules/rule set missing"
    except Exception as e:
        reason = f"unparseable ({e})"
    quarantine = dest.with_suffix(dest.suffix + ".corrupt")
    dest.replace(quarantine)   # set aside, never silently overwritten
    log(f"  {dest.name}: {reason} -> moved to {quarantine.name}, will re-run")
    return False


def another_instance_alive() -> bool:
    """Lockfile guard: the logon autostart may fire while a run is active.

    The PID must belong to a process whose command line actually runs this script --
    checking only "is some python alive at that PID" would false-positive on a recycled
    PID (this machine runs many python processes) and would then block the watchdog's
    restart, defeating the mechanism it is there to protect.
    """
    lock = OUT / "runner.lock"
    if lock.exists():
        try:
            pid = int(lock.read_text().strip())
            out = subprocess.run(
                ["wmic", "process", "where", f"ProcessId={pid}", "get", "CommandLine"],
                capture_output=True, text=True, timeout=30).stdout
            if "run_exp_window.py" in out:
                return True
        except Exception:
            pass
    lock.write_text(str(os.getpid()), encoding="utf-8")
    return False


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    if another_instance_alive():
        print("another run_exp_window instance is alive; exiting (runner.lock)")
        return 0
    units = MVTEC + VISA
    cfgs = {o: published_cfg(o) for o in units}
    mp = {o: cfgs[o]["eval"][0] * cfgs[o]["eval"][1] / 1e6 for o in units}
    st = load_status()
    log(f"=== run_exp_window start: {len(units)} units, seed 42, --exp-rules ===")
    done_before = [o for o in units if unit_done(OUT / f"shootout_{o}_expw.json")]
    if done_before:
        log(f"resume: {len(done_before)}/{len(units)} already done "
            f"({', '.join(done_before)})")
    log(f"ETA: {eta_line(st, units, mp)}")

    failed = []
    for i, obj in enumerate(units, 1):
        dest = OUT / f"shootout_{obj}_expw.json"
        if unit_done(dest):
            continue
        (eh, ew), patches = cfgs[obj]["eval"], cfgs[obj]["patches"]
        log(f"[{i}/{len(units)}] {obj} {eh}x{ew} ({patches} patches, {mp[obj]:.1f} MP) "
            f"starting -> {obj}.unit.log")
        st["current"] = {"object": obj, "unit": f"{i}/{len(units)}",
                         "started_at": f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}",
                         "mp": mp[obj]}
        save_status(st)
        t0 = time.time()
        env = {**os.environ, "PYTHONUNBUFFERED": "1"}   # unit.log must stream live
        stop_hb = threading.Event()

        def heartbeat():   # liveness signal: a stale heartbeat means the runner DIED
            while not stop_hb.wait(60):
                st["heartbeat_at"] = f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}"
                save_status(st)

        hb = threading.Thread(target=heartbeat, daemon=True)
        hb.start()
        try:
            with (OUT / f"{obj}.unit.log").open("w", encoding="utf-8") as lf:
                rc = subprocess.run(
                    [sys.executable, str(ROOT / "experiments" / "run_shootout.py"),
                     "--object", obj, "--eval-size", str(eh), str(ew),
                     "--carrier-patches", str(patches), "--seed", "42", "--exp-rules",
                     "--tag", "_expw", "--out", str(OUT)],
                    cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT, env=env).returncode
        finally:
            stop_hb.set()
        mins = (time.time() - t0) / 60
        st.pop("current", None)
        if rc != 0 or not unit_done(dest):
            log(f"[{i}/{len(units)}] {obj} FAILED rc={rc} after {mins:.1f} min "
                f"(bkz. {obj}.unit.log)")
            failed.append(obj)
        else:
            st["durations_min"][obj] = round(mins, 1)
            log(f"[{i}/{len(units)}] {obj} done in {mins:.1f} min | "
                f"ETA: {eta_line(st, units, mp)}")
        save_status(st)

    done = [o for o in units if (OUT / f"shootout_{o}_expw.json").exists()]
    log(f"=== finished: {len(done)}/{len(units)} on disk, {len(failed)} failed ===")
    if len(done) == len(units):
        log("all 11 present -> next: python scripts/validate_exp_incoming.py "
            "results/exp_window  &&  python scripts/exp_window_report.py")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
