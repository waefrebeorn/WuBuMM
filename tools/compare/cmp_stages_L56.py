import numpy as np
C_DIR = "C:/Users/eman5/WuBuMM/build"
P_DIR = "E:/WuBuMM/verify"
# C dbg_dump("gate") is POST-combine silu(gate)*up; Python "gate" is pre-silu. Skip "gate".
STAGES = ["ln1", "attn", "postattn", "ln2", "out"]
for L in (5, 6):
    print("=== L%d ===" % L)
    for st in STAGES:
        cf = "%s/dbg_L%d_pos0_%s.bin" % (C_DIR, L, st)
        pf = "%s/ref_L%d_pos0_%s.bin" % (P_DIR, L, st)
        try:
            a = np.fromfile(cf, dtype=np.float32)
            b = np.fromfile(pf, dtype=np.float32)
            if a.shape != b.shape:
                print("  %-9s SHAPE MISMATCH c%s vs p%s" % (st, a.shape, b.shape)); continue
            na = np.linalg.norm(a); nb = np.linalg.norm(b)
            cos = float(np.dot(a, b) / (na * nb + 1e-20))
            print("  %-9s cos=%.6f  C_rms=%.4f  Py_rms=%.4f" % (st, cos, na/np.sqrt(len(a)), nb/np.sqrt(len(b))))
        except Exception as e:
            print("  %-9s ERR %s" % (st, e))
