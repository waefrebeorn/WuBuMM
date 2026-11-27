#!/usr/bin/env python3
"""record_ledger.py — append a provenance row to docs/LEDGER.md with the next free id.

The doctrine says every quoted number gets a ledger row. This makes the easy path the
correct path: one command, and the row carries machine, commit, date automatically.

  python tools/record_ledger.py --value "1 step 71.2 s" \
      --cmd "H3_NO_DEBUG=1 ./build/h3vk2_pi_tiled.exe <ckpt> 1 out.bin" \
      --note "first run after residency change; latent eebe29c5 unchanged"
"""
import argparse
import datetime as dt
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LEDGER = os.path.join(ROOT, "docs", "LEDGER.md")


def git(*a):
    try:
        return subprocess.run(["git", "-C", ROOT, *a], capture_output=True,
                              text=True, timeout=20).stdout.strip()
    except Exception:                                              # noqa: BLE001
        return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--value", required=True, help="the measurement, with units")
    ap.add_argument("--cmd", required=True, help="exact command/flags")
    ap.add_argument("--note", default="", help="caveats, retractions, what it supersedes")
    ap.add_argument("--machine", default="Ryzen 5 3600 / 64 GB / RTX 2080 SUPER Gen3 x16")
    a = ap.parse_args()

    text = open(LEDGER, encoding="utf-8").read() if os.path.exists(LEDGER) else ""
    ids = [int(m) for m in re.findall(r"^\*\*L(\d+)\*\*", text, re.M)]
    next_id = (max(ids) + 1) if ids else 1
    commit = git("rev-parse", "--short", "HEAD") or "uncommitted"
    dirty = " (+dirty)" if git("status", "--porcelain") else ""
    today = dt.date.today().isoformat()

    row = (f"\n**L{next_id:02d}** | {a.value} | `{a.cmd}` | {a.machine} | "
           f"{commit}{dirty} | {today} |\n{a.note}\n")
    with open(LEDGER, "a", encoding="utf-8") as f:
        f.write(row)
    print(f"appended L{next_id:02d} ({commit}{dirty})")


if __name__ == "__main__":
    sys.exit(main())
