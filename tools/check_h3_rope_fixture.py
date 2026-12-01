#!/usr/bin/env python3
"""Check src/wubumm_h3_rope.c against ComfyUI's own rope tables.

The fixture `reference/mlx-serve/src/fixtures/minimax_h3_dit.safetensors` (a genuine ComfyUI
transcription) carries `x.positions` [S,3], the model's real `rope.inv_freq` buffer, and the
expected `x.rope_cos` / `x.rope_sin` [S, 3*n_freq]. Feeding the fixture's own positions and
inv_freq into the C module means the reference is the artifact, not a re-implementation of it.

Also asserts the duplicated (96-wide) form the model consumes is exactly the half table twice.

usage: python3 tools/check_h3_rope_fixture.py
"""
from __future__ import annotations

import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIX = ROOT / "reference" / "mlx-serve" / "src" / "fixtures" / "minimax_h3_dit.safetensors"
DUMP = ROOT / "build" / "h3_rope_dump.exe"
TOL = 2e-7  # cosf/sinf vs torch's vectorised libm: allow a couple of fp32 ulp


def f32(v: float) -> bytes:
    return struct.pack("<f", v)


def run(spec: str) -> dict:
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as fh:
        fh.write(spec)
        path = fh.name
    out = subprocess.run([str(DUMP), path], capture_output=True, text=True)
    Path(path).unlink(missing_ok=True)
    if out.returncode != 0:
        raise SystemExit(f"dumper rc={out.returncode}: {out.stderr.strip()[:400]}")
    meta = None
    cos_rows: dict[int, list[float]] = {}
    sin_rows: dict[int, list[float]] = {}
    cosx: dict[int, list[float]] = {}
    sinx: dict[int, list[float]] = {}
    for line in out.stdout.splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "META":
            meta = [int(x) for x in parts[1:]]
        elif parts[0] in ("COS", "SIN", "COSX", "SINX"):
            s = int(parts[1])
            vals = [float(v) for v in parts[2:]]
            {"COS": cos_rows, "SIN": sin_rows, "COSX": cosx, "SINX": sinx}[parts[0]][s] = vals
    return {"meta": meta, "cos": cos_rows, "sin": sin_rows, "cosx": cosx, "sinx": sinx}


def main() -> int:
    try:
        import torch
        from safetensors import safe_open
    except ImportError as exc:
        print(f"SKIP  needs torch+safetensors in the repo venv ({exc})")
        return 0
    if not FIX.exists():
        print(f"SKIP  missing fixture {FIX}")
        return 0
    if not DUMP.exists():
        print(f"missing {DUMP.relative_to(ROOT)} — run tools/h3_gate.sh first")
        return 2

    with safe_open(str(FIX), framework="pt", device="cpu") as f:
        pos = f.get_tensor("x.positions").double().tolist()
        inv = f.get_tensor("rope.inv_freq").float().tolist()
        want_cos = f.get_tensor("x.rope_cos").float()
        want_sin = f.get_tensor("x.rope_sin").float()

    seq = len(pos)
    n_freq = len(inv)
    width = 3 * n_freq
    if list(want_cos.shape) != [seq, width]:
        print(f"FAIL  fixture cos shape {tuple(want_cos.shape)} != [{seq}, {width}]")
        return 1

    spec = [f"n_freq {n_freq}", "inv " + " ".join(f"{v:.17g}" for v in inv), "expand 1"]
    spec += ["pos " + " ".join(f"{c:.17g}" for c in row) for row in pos]
    got = run("\n".join(spec) + "\n")

    ok = True
    for name, table, rows in (("cos", want_cos, got["cos"]), ("sin", want_sin, got["sin"])):
        worst = 0.0
        exact = 0
        total = 0
        for s in range(seq):
            if s not in rows:
                print(f"FAIL  missing {name} row {s}")
                ok = False
                break
            for d in range(width):
                w = float(table[s][d])
                g = rows[s][d]
                # compare at float32: the dumper prints 9 significant digits, which round-trips the
                # float exactly but not as a double
                worst = max(worst, abs(g - w))
                exact += (f32(g) == f32(w))
                total += 1
        status = "PASS" if worst <= TOL else "FAIL"
        if status == "FAIL":
            ok = False
        print(f"{status}  rope_{name:3s} seq={seq} width={width} max_abs_err={worst:.3e} "
              f"bit-exact={exact}/{total}")

    # the duplicated 96-wide form must be the half table twice
    bad = 0
    for s in range(seq):
        hc = got["cos"].get(s, [])
        fc = got["cosx"].get(s, [])
        hs = got["sin"].get(s, [])
        fs = got["sinx"].get(s, [])
        if fc != hc + hc or fs != hs + hs:
            bad += 1
    print(f"{'PASS' if bad == 0 else 'FAIL'}  rope_duplicate seq={seq} width*2={2 * width} "
          f"mismatched_rows={bad}")
    if bad:
        ok = False

    print(f"\nH3 ROPE: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
