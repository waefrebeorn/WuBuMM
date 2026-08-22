"""Compare C per-layer (short NTOK) vs TRUE short per-layer.
Usage: python tools/compare/cmp_perlayer_short.py"""
import numpy as np, os, glob
C_DIR="build"
T_DIR=r"D:/WuBuMM_build/reference_outputs/per_layer_short"
NL=36
print(f"{'L':>3} {'cosine':>9} {'C_norm':>10} {'T_norm':>10}  flag")
first_bad=-1
for l in range(NL):
    cf=f"{C_DIR}/c_layer_{l:02d}.bin"
    tf=f"{T_DIR}/layer_{l+1:02d}.bin"
    if not os.path.exists(cf) or not os.path.exists(tf):
        print(f"{l:>3}  MISSING C={os.path.exists(cf)} T={os.path.exists(tf)}"); continue
    a=np.fromfile(cf,dtype=np.float32); b=np.fromfile(tf,dtype=np.float32)
    c=float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)))
    cn=float(np.linalg.norm(a)); tn=float(np.linalg.norm(b))
    flag=""
    if c<0.99 and first_bad<0: first_bad=l; flag="  <-- FIRST DIVERGE"
    print(f"{l:>3} {c:>9.5f} {cn:>10.3f} {tn:>10.3f}{flag}")
print("FIRST diverging layer:", first_bad)
