#!/usr/bin/env python3
"""Compare two H3 latents: cosine, max abs diff, and whether the bytes are identical.

Usage: compare_latents.py A.bin B.bin [ref_label]
Reshapes to the 448x256 geometry (7,16,28 latent x 24 channels) when the size matches,
otherwise compares flat.
"""
import sys, hashlib
import numpy as np

def load(p):
    with open(p, "rb") as f:
        head = f.read(8)
    a = np.fromfile(p, dtype=np.float32, offset=8)
    return a

def main():
    if len(sys.argv) < 3:
        sys.exit("usage: compare_latents.py A.bin B.bin")
    pa, pb = sys.argv[1], sys.argv[2]
    a, b = load(pa), load(pb)
    if a.size != b.size:
        sys.exit(f"SIZE MISMATCH: {pa} has {a.size} floats, {pb} has {b.size}")
    ha = hashlib.md5(open(pa, "rb").read()).hexdigest()[:16]
    hb = hashlib.md5(open(pb, "rb").read()).hexdigest()[:16]
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    cos = float(np.dot(a, b) / denom) if denom > 0 else float("nan")
    md = float(np.max(np.abs(a - b)))
    rms_a = float(np.sqrt(np.mean(a * a)))
    rms_d = float(np.sqrt(np.mean((a - b) ** 2)))
    print(f"A {pa}  md5={ha}  rms={rms_a:.6f}")
    print(f"B {pb}  md5={hb}  rms={np.sqrt(np.mean(b*b)):.6f}")
    print(f"cos {cos:.9f}   maxdiff {md:.6f}   rel_rms {rms_d/(rms_a or 1):.3e}")
    print(f"identical bytes: {ha == hb}")
    print("VERDICT:", "PASS (>=0.999)" if cos >= 0.999 else "FAIL", "| bit-exact" if ha == hb else "| not bit-exact")

if __name__ == "__main__":
    main()
