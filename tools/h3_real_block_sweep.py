#!/usr/bin/env python3
"""Sweep real-weight H3 block parity across representative DiT blocks."""
import os
import re
import subprocess
import sys

BLOCKS = [int(x) for x in sys.argv[1:]] or [0, 1, 2, 25, 49]
PY = r".venv_wubumm/Scripts/python.exe"
C = r"build/h3_c_block_real.exe"
results = []

for b in BLOCKS:
    d = f"build/h3ref_real_b{b}"
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env["H3_BLOCK"] = str(b)
    env["H3REF_DIR"] = d
    env["H3_TE_DIM"] = "8"
    print(f"[block {b}] generating spec reference ...", flush=True)
    r = subprocess.run([PY, "tools/h3_real_block_ref.py"], env=env,
                       capture_output=True, text=True, errors="replace")
    if r.returncode != 0:
        print(f"[block {b}] REF FAILED: {r.stdout[-400:]}{r.stderr[-400:]}")
        results.append((b, None, None))
        continue
    r2 = subprocess.run([C], env=env, capture_output=True, text=True, errors="replace")
    out = r2.stdout + r2.stderr
    m = re.search(r"cosine\s*=\s*([0-9.]+)", out)
    md = re.search(r"maxdiff\s*=\s*([eE0-9.+-]+)", out)
    cos = float(m.group(1)) if m else None
    maxd = float(md.group(1)) if md else None
    print(f"[block {b}] cosine={cos} maxdiff={maxd} exit={r2.returncode}", flush=True)
    results.append((b, cos, maxd))

print("\n=== REAL-WEIGHT H3 BLOCK PARITY SWEEP ===")
for b, cos, maxd in results:
    status = "PASS" if (cos is not None and cos >= 0.999) else "FAIL"
    print(f"block {b:2d}: cosine={cos} maxdiff={maxd} -> {status}")
ok = all(c is not None and c >= 0.999 for _, c, _ in results)
print("SWEEP", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
