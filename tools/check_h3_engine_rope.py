#!/usr/bin/env python3
"""Assert the production engine binary really switches rotary basis on a take directory.

This is the wiring test for `wubumm_h3_rope_tables_from_dir` as called by
`src/wubumm_h3_engine.c`: it runs the shipped exe's `--rope-check` mode (no weights needed) against
three take directories and checks the reported basis, so a refactor that silently drops the packed
path fails the gate instead of quietly emitting a 1-D rotation.

usage: python3 tools/check_h3_engine_rope.py
"""
from __future__ import annotations

import json
import shutil
import struct
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXE = ROOT / "build" / "wubumm_h3_engine.exe"
DEMO = ROOT / "build" / "_gate_take"


def run(dir_path: Path, tokens: int) -> tuple[int, str]:
    p = subprocess.run([str(EXE), "--rope-check", str(dir_path), str(tokens)],
                       capture_output=True, text=True)
    return p.returncode, (p.stdout + p.stderr).strip()


def main() -> int:
    if not EXE.exists():
        print(f"missing {EXE.relative_to(ROOT)} — run build_h3_engine.sh")
        return 2
    ok = True

    # 1. wired take: positions + the checkpoint's inv_freq
    if DEMO.exists():
        shutil.rmtree(DEMO)
    DEMO.mkdir(parents=True)
    (DEMO / "positions.txt").write_text(
        "# gate demo\n0 0 0\n1.6666666666666667 0 0\n0 0 -1\n55 1 2\n", encoding="utf-8")
    (DEMO / "rope_inv_freq.f32").write_bytes(
        struct.pack("<16f", *[10000.0 ** (-i / 16.0) for i in range(16)]))
    rc, out = run(DEMO, 4)
    good = rc == 0 and "packed" in out
    print(f"{'PASS' if good else 'FAIL'}  engine rope: wired take -> packed basis (rc={rc})")
    ok &= good

    # 2. row count that does not match the engine's token count must not be used
    rc, out = run(DEMO, 5)
    good = rc == 3 and "LEGACY" in out and "has 4 rows" in out
    print(f"{'PASS' if good else 'FAIL'}  engine rope: mismatched rows -> legacy (rc={rc})")
    ok &= good

    # 3. a take with no layout keeps the legacy basis
    bare = ROOT / "build" / "_gate_take_bare"
    if bare.exists():
        shutil.rmtree(bare)
    bare.mkdir(parents=True)
    rc, out = run(bare, 4)
    good = rc == 3 and "LEGACY" in out
    print(f"{'PASS' if good else 'FAIL'}  engine rope: bare take -> legacy (rc={rc})")
    ok &= good

    shutil.rmtree(DEMO, ignore_errors=True)
    shutil.rmtree(bare, ignore_errors=True)
    print(f"\nENGINE ROPE WIRING: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
