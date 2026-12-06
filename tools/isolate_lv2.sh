#!/usr/bin/env bash
# Isolate level-2 divergence by dumping every stage for one block in both
# modes and comparing them stage by stage. The first stage that differs is
# the bug; everything before it is innocent.
set -u
cd /d/WuBu/WuBuMM || exit 1
M="C:/HOT/models/h3/minimax_h3_pi2step_i8.safetensors"
EXE=build/h3vk2_pi_tiled_b42.exe
A=C:/HOT/cache/lv1_dump
B=C:/HOT/cache/lv2_dump
mkdir -p "$A" "$B"

for lv in 1 2; do
  dst=$A; [ "$lv" = "2" ] && dst=$B
  H3_GEMM_I8RAW=$lv H3_TIMING=1 "$EXE" "$M" 1 C:/HOT/cache/iso$lv.bin \
      > /dev/null 2> "C:/HOT/cache/iso$lv.log"
  echo "lv=$lv rc=$?"
  for f in build/c_*.bin; do cp "$f" "$dst/" 2>/dev/null; done
done

python - <<'PY'
import os, glob
import numpy as np
A, B = "C:/HOT/cache/lv1_dump", "C:/HOT/cache/lv2_dump"
rows = []
for p in sorted(glob.glob(A + "/c_*.bin")):
    name = os.path.basename(p)
    q = os.path.join(B, name)
    if not os.path.exists(q):
        continue
    a = np.fromfile(p, dtype=np.uint8)
    b = np.fromfile(q, dtype=np.uint8)
    if a.shape != b.shape:
        rows.append((name, "shape", len(a), len(b)))
        continue
    same = np.array_equal(a, b)
    af = a.view(np.float32) if a.size % 4 == 0 else None
    bf = b.view(np.float32) if b.size % 4 == 0 else None
    if same:
        rows.append((name, "IDENTICAL", 0.0, 0.0))
    elif af is not None:
        na, nb = np.linalg.norm(af), np.linalg.norm(bf)
        cos = float(af @ bf / (na * nb)) if na and nb else 0.0
        rows.append((name, "DIFF", cos, float(np.max(np.abs(af - bf)))))
    else:
        rows.append((name, "DIFF", float("nan"), 0.0))

for name, st, cos, mx in rows:
    if st == "IDENTICAL":
        print(f"{name:28s} IDENTICAL")
    elif st == "shape":
        print(f"{name:28s} SHAPE {cos} vs {mx}")
    else:
        print(f"{name:28s} DIFF cos={cos:.9f} maxabs={mx:.3e}")
PY
