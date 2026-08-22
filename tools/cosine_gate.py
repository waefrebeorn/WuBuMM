#!/usr/bin/env python3
"""
cosine_gate.py — WuBuMM component-swap governance harness.

The "swap superior tech like Legos, governed by proper cosine-similarity tuning"
system. For any engine module, compare a CANDIDATE component's outputs against a
REFERENCE ANCHOR (PyTorch reference run, or the published hidden states) and accept
the swap only if cosine >= tolerance. Uses the C11 wubumm_cosine gate via ctypes so
the decision math is identical to the engine's.

Usage:
  python cosine_gate.py --name flow_transformer --tol 0.99 \
      --cand cand_outputs.npy --anchor anchor_outputs.npy [--strict]

Outputs ACCEPT/REJECT + per-probe cosine. Exit 0 = accept, 1 = reject.
"""
import sys, os, argparse, ctypes, glob

# locate the compiled C gate
_HERE = os.path.dirname(os.path.abspath(__file__))
_CANDIDATES = [os.path.join(_HERE, "..", "build", "libwubumm_cosine.dll"),
               os.path.join(_HERE, "..", "build", "wubumm_cosine.dll"),
               glob.glob(os.path.join(_HERE, "..", "build", "*.dll"))]
_lib = None
for c in _CANDIDATES:
    if isinstance(c, list):
        for cc in c:
            if os.path.exists(cc) and "cosine" in cc.lower():
                _lib = cc; break
    elif c and os.path.exists(c):
        _lib = c; break
if not _lib:
    # build it on the fly if missing
    os.system(f"gcc -shared -O2 -I {os.path.join(_HERE,'..','src')} "
              f"{os.path.join(_HERE,'..','src','wubumm_cosine.c')} -o "
              f"{os.path.join(_HERE,'..','build','wubumm_cosine.dll')}")
    _lib = os.path.join(_HERE, "..", "build", "wubumm_cosine.dll")

try:
    _C = ctypes.CDLL(_lib)
except Exception as e:
    print(f"FATAL: cannot load cosine gate lib ({_lib}): {e}"); sys.exit(2)

_C.wubumm_cosine.restype = ctypes.c_float
_C.wubumm_cosine.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]
_C.wubumm_cosine_gate_create.restype = ctypes.c_void_p
_C.wubumm_cosine_gate_create.argtypes = [ctypes.c_char_p, ctypes.c_float]
_C.wubumm_cosine_gate_probe.restype = ctypes.c_int
_C.wubumm_cosine_gate_probe.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]
_C.wubumm_cosine_gate_verdict.restype = ctypes.c_int
_C.wubumm_cosine_gate_verdict.argtypes = [ctypes.c_void_p, ctypes.c_int]
_C.wubumm_cosine_gate_min.restype = ctypes.c_float
_C.wubumm_cosine_gate_min.argtypes = [ctypes.c_void_p]
_C.wubumm_cosine_gate_mean.restype = ctypes.c_float
_C.wubumm_cosine_gate_mean.argtypes = [ctypes.c_void_p]
_C.wubumm_cosine_gate_destroy.argtypes = [ctypes.c_void_p]

import numpy as np

def gate(name, tol, cand_files, anchor_files, strict=True):
    g = _C.wubumm_cosine_gate_create(name.encode(), tol)
    results = []
    for cf, af in zip(cand_files, anchor_files):
        c = np.load(cf).astype(np.float32).ravel()
        a = np.load(af).astype(np.float32).ravel()
        n = min(len(c), len(a))
        if n == 0:
            continue
        pc = (c[:n]).ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        pa = (a[:n]).ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        cos = _C.wubumm_cosine(pc, pa, n)
        ok = _C.wubumm_cosine_gate_probe(g, pc, pa, n)
        results.append((os.path.basename(cf), cos, ok))
    verdict = _C.wubumm_cosine_gate_verdict(g, 1 if strict else 0)
    mn = _C.wubumm_cosine_gate_min(g)
    mean = _C.wubumm_cosine_gate_mean(g)
    _C.wubumm_cosine_gate_destroy(g)
    return verdict, mn, mean, results

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--tol", type=float, default=0.99)
    ap.add_argument("--cand", nargs="+", required=True)
    ap.add_argument("--anchor", nargs="+", required=True)
    ap.add_argument("--strict", action="store_true", default=True)
    ap.add_argument("--lenient", dest="strict", action="store_false")
    a = ap.parse_args()
    if len(a.cand) != len(a.anchor):
        print("FATAL: --cand and --anchor must have equal length"); sys.exit(2)
    verdict, mn, mean, results = gate(a.name, a.tol, a.cand, a.anchor, a.strict)
    print(f"\n=== COSINE GATE: {a.name} (tol={a.tol}, {'strict' if a.strict else 'lenient'}) ===")
    for fn, cos, ok in results:
        print(f"  {fn:40s} cos={cos:.6f}  {'PASS' if ok else 'FAIL'}")
    print(f"  min={mn:.6f}  mean={mean:.6f}  -> {'ACCEPT' if verdict else 'REJECT'}")
    sys.exit(0 if verdict else 1)

if __name__ == "__main__":
    main()
