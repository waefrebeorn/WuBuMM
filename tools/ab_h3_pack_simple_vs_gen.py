#!/usr/bin/env python3
"""ab_h3_pack_simple_vs_gen.py — compare the two REAL C packers, byte-exact on POS.

The simple packer (src/wubumm_h3_pack.c) and the general builder
(src/wubumm_h3_pack_gen.c) are supposed to produce the same packed layout when the
general builder is given no references (t2va / fl2va). An earlier in-conversation
cross-check compared two *Python reimplementations* of the algorithms and reported a
1-ulp difference (15.333333333333334 vs 15.333333333333332); that harness was never
saved, so it could not be trusted. This compares the shipping C: both dumpers print
"POS %.17g %.17g %.17g %d", so the check is textual and exact — no tolerance.

usage: python3 tools/ab_h3_pack_simple_vs_gen.py
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SIMPLE = ROOT / "build" / "h3_pack_dump.exe"
GEN = ROOT / "build" / "h3_pack_gen_dump.exe"

# name, text, latent_t, h, w, pt, ph, pw, audio_t, keyframe_latent_t (0 = none)
CASES = [
    ("t2va-min", 7, 7, 16, 16, 1, 2, 2, 8, 0),
    ("t2va-tall", 5, 11, 32, 32, 1, 2, 2, 13, 0),
    ("t2va-odd", 3, 9, 24, 40, 1, 2, 2, 6, 0),
    ("fl2va-first", 7, 7, 16, 16, 1, 2, 2, 8, 1),
]


def run_simple(text, lt, h, w, pt, ph, pw, at, kf):
    anchors = "first" if kf else "none"
    args = [str(SIMPLE), str(text), str(lt), str(h), str(w), str(pt), str(ph), str(pw),
            str(at), "2", "1", "0", anchors]
    out = subprocess.run(args, capture_output=True, text=True)
    if out.returncode != 0:
        raise SystemExit(f"simple failed ({out.returncode}): {out.stderr.strip()[:300]}")
    return [ln for ln in out.stdout.splitlines() if ln.startswith("POS ")]


def run_gen(text, lt, h, w, pt, ph, pw, at, kf):
    spec = [f"text {text}", f"target {lt} {h} {w}", f"patch {pt} {ph} {pw}", f"audio {at}"]
    if kf:
        spec.append(f"keyframe 0 {kf} 0")
    with tempfile.NamedTemporaryFile("w", suffix=".spec", delete=False) as fh:
        fh.write("\n".join(spec) + "\n")
        path = fh.name
    try:
        out = subprocess.run([str(GEN), path], capture_output=True, text=True)
    finally:
        Path(path).unlink(missing_ok=True)
    if out.returncode != 0:
        raise SystemExit(f"gen failed ({out.returncode}): {out.stderr.strip()[:300]}")
    return [ln for ln in out.stdout.splitlines() if ln.startswith("POS ")]


def main() -> int:
    failed = 0
    for name, text, lt, h, w, pt, ph, pw, at, kf in CASES:
        a = run_simple(text, lt, h, w, pt, ph, pw, at, kf)
        b = run_gen(text, lt, h, w, pt, ph, pw, at, kf)
        if len(a) != len(b):
            print(f"FAIL {name:12s} row count simple={len(a)} gen={len(b)}")
            failed += 1
            continue
        diffs = [(i, a[i], b[i]) for i in range(len(a)) if a[i] != b[i]]
        if diffs:
            i, x, y = diffs[0]
            print(f"FAIL {name:12s} {len(diffs)}/{len(a)} rows differ; first at {i}:\n  simple {x}\n  gen    {y}")
            failed += 1
        else:
            print(f"PASS {name:12s} {len(a)} rows byte-identical")
    print(f"\nSIMPLE-vs-GEN: {'FAIL' if failed else 'PASS'} ({len(CASES) - failed}/{len(CASES)})")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
