"""cmp_layer.py — cosine-compare C layer-L stages vs HF reference.

Usage: .venv_wubumm/Scripts/python.exe tools/compare/cmp_layer.py <layer>
Reads build/dbg_L<L>_{stage}.bin (C) and D:/WuBuMM_build/reference_outputs/ref_L<L>_{stage}.bin (HF).
Flags the first divergent stage (cos < 0.99 or rel-maxabs > 0.1).
"""
import sys
import numpy as np

L = int(sys.argv[1])
C = r"C:/Users/eman5/WuBuMM/build"
REF = r"D:/WuBuMM_build/reference_outputs"
STAGES = [("ln1", 4096), ("attn", 4096), ("postattn", 4096),
          ("ln2", 4096), ("gate", 12288), ("out", 4096)]

first_div = None
for name, n in STAGES:
    a = np.fromfile(f"{C}/dbg_L{L}_{name}.bin", dtype=np.float32)
    b = np.fromfile(f"{REF}/ref_L{L}_{name}.bin", dtype=np.float32)
    if a.size != b.size:
        print(f"{name:10s} SIZE MISMATCH C={a.size} ref={b.size}")
        first_div = first_div or name
        continue
    cos = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)
    ma = float(np.max(np.abs(a - b)))
    rel = ma / (np.linalg.norm(b) + 1e-12)
    flag = "  <-- DIVERGED" if (cos < 0.99 or rel > 0.1) else ""
    if flag and not first_div:
        first_div = name
    print(f"{name:10s} cos={cos:.5f}  maxabs={ma:.4f}  rel={rel:.4f}{flag}")
print()
print(f"FIRST DIVERGENT STAGE: {first_div or 'NONE (layer matches)'}")
