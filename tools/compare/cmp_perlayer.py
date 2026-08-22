"""Compare C per-layer hidden states vs TRUE (reference_pipeline) per-layer.
Reports cosine + norm at each layer, and the FIRST layer where cosine drops < 0.99.
Usage: python tools/compare/cmp_perlayer.py"""
import numpy as np, os
C_DIR="build"
T_DIR=r"D:/WuBuMM_build/reference_outputs/per_layer"
NL=36
print(f"{'L':>3} {'cosine':>9} {'C_norm':>10} {'T_norm':>10}  flag")
first_bad=-1
for l in range(NL):
    a=np.fromfile(f"{C_DIR}/c_layer_{l:02d}.bin",dtype=np.float32)
    b=np.fromfile(f"{T_DIR}/layer_{l+1:02d}.bin",dtype=np.float32)  # true: layer_{1..36} (0=embed)
    if a.size==0 or b.size==0:
        print(f"{l:>3}  MISSING  (C={a.size} T={b.size})"); continue
    c=float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)))
    cn=float(np.linalg.norm(a)); tn=float(np.linalg.norm(b))
    flag=""
    if c<0.99 and first_bad<0: first_bad=l; flag="  <-- FIRST DIVERGE"
    print(f"{l:>3} {c:>9.5f} {cn:>10.3f} {tn:>10.3f}{flag}")
print("FIRST diverging layer:", first_bad)
