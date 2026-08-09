"""Snapshot the public MVTec AD 2 leaderboard.

The benchmark front-end is a JS SPA; the data behind it comes from a public, unauthenticated
endpoint that the bundle calls directly:

    GET https://www.benchmark.mvtec.com/v1/leaderboard

Discovered on 2026-07-25 by reading /assets/index-*.js. No API key, no login.

Writes results/leaderboard_snapshot_<YYYY-MM-DD>.json so that every claim in
notes/leaderboard_intel.md can be re-derived from a dated artefact.
"""

from __future__ import annotations

import datetime as dt
import json
import sys
import urllib.request
from pathlib import Path

URL = "https://www.benchmark.mvtec.com/v1/leaderboard"
ROOT = Path(__file__).resolve().parent.parent


def main():
    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    stamp = dt.date.today().isoformat()
    out = out_dir / f"leaderboard_snapshot_{stamp}.json"

    req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as r:
        raw = r.read()

    entries = json.loads(raw)
    if not isinstance(entries, list):
        sys.exit(f"unexpected payload type: {type(entries)}")

    out.write_bytes(raw)
    print(f"wrote {out}  ({len(entries)} entries, {len(raw)} bytes)")
    print(f"next: python scripts/analyze_leaderboard.py {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
