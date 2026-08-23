"""Per-token, per-layer cosine: C vs TRUE (short run).
Finds first TOKEN where L0 (or any layer) diverges.
Usage: python tools/compare/cmp_pertok.py [maxtok]
"""
import numpy as np, os, sys
C_DIR="build"
T_DIR=r"E:/WuBuMM/build/reference_outputs/per_layer_short"
maxtok=int(sys.argv[1]) if len(sys.argv)>1 else 8
NL=37  # hidden states: 0=embed,1=L0,...,36=L35
print(f"{'tok':>3} {'L':>3} {'cosine':>9} {'C_norm':>9} {'T_norm':>9}")
first_bad=None
for t in range(maxtok):
    for L in range(NL):
        cf=f"{C_DIR}/c_t{t:02d}_L{L:02d}.bin"
        tf=f"{T_DIR}/tok_{t:02d}_L{L:02d}.bin"
        if not (os.path.exists(cf) and os.path.exists(tf)): continue
        a=np.fromfile(cf,dtype=np.float32); b=np.fromfile(tf,dtype=np.float32)
        c=float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)))
        if c<0.99 and first_bad is None:
            first_bad=(t,L,c)
            print(f"{t:>3} {L:>3} {c:>9.5f} {np.linalg.norm(a):>9.2f} {np.linalg.norm(b):>9.2f}  <-- FIRST")
        elif L in (1,2) or (first_bad and L==first_bad[1]+1):
            print(f"{t:>3} {L:>3} {c:>9.5f} {np.linalg.norm(a):>9.2f} {np.linalg.norm(b):>9.2f}")
print("FIRST divergence:", first_bad)
