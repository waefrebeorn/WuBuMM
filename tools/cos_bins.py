#!/usr/bin/env python3
"""Compare two engine outputs (raw f32 dumps) with the one-to-one gate.

Usage: cos_bins.py <a.bin> <b.bin>
Reports cos, maxabs, and the count of elements differing by more than 1e-6.
Gate for a *same-path* regression is cos == 1.0 and maxabs == 0.0; a cross-path
(cuda vs vulkan) comparison is a quality check, not a bit-exactness claim.
"""
import sys
import struct

def load(p):
    with open(p, "rb") as f:
        raw = f.read()
    n = len(raw) // 4
    return struct.unpack("<%df" % n, raw[: n * 4]), raw

def main():
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    a, ra = load(sys.argv[1])
    b, rb = load(sys.argv[2])
    if len(ra) != len(rb):
        print(f"SIZE MISMATCH: {len(ra)} vs {len(rb)} bytes")
        return 1
    n = len(a)
    dot = aa = bb = 0.0
    maxabs = 0.0
    over = 0
    nan = 0
    for x, y in zip(a, b):
        if x != x or y != y:
            nan += 1
            continue
        dot += x * y
        aa += x * x
        bb += y * y
        d = abs(x - y)
        if d > maxabs:
            maxabs = d
        if d > 1e-6:
            over += 1
    cos = dot / ((aa ** 0.5) * (bb ** 0.5)) if aa > 0 and bb > 0 else float("nan")
    print(f"elements   {n}")
    print(f"cos        {cos:.9f}")
    print(f"maxabs     {maxabs:.3e}")
    print(f"|d|>1e-6   {over} ({100.0*over/max(n,1):.4f}%)")
    if nan:
        print(f"non-finite {nan}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
