#!/usr/bin/env python3
"""Compare two VAE patch files (or decoded frame tensors) and print the parity numbers.

Gates, not vibes:
    COS >= 0.999  identical enough to call a port done
    COS >= 0.99   same image, small numeric drift
    COS <  0.99   NOT the same decode -- a bug, do not ship it

Usage:
    python3 tools/vae_compare.py build/vae_cpu_pi2.bin build/vae_gpu_pi2.bin
    python3 tools/vae_compare.py a.bin b.bin --frames 448 256   # interpret as rgb planes
"""
import sys

import numpy as np


def load(path):
    a = np.fromfile(path, dtype=np.float32).astype(np.float64)
    return a


def report(a, b):
    n = min(a.size, b.size)
    if a.size != b.size:
        print(f"  SIZE MISMATCH: {a.size} vs {b.size} (comparing first {n})")
    x, y = a[:n], b[:n]
    nx, ny = np.linalg.norm(x), np.linalg.norm(y)
    cos = float(x @ y / (nx * ny + 1e-12))
    d = np.abs(x - y)
    print(f"  n          {n}")
    print(f"  COS        {cos:.6f}   {'PASS (>=0.999)' if cos >= 0.999 else 'FAIL'}")
    print(f"  max |diff| {d.max():.4f}")
    print(f"  mean|diff| {d.mean():.5f}")
    print(f"  std a/b    {x.std():.4f} / {y.std():.4f}")
    print(f"  mean a/b   {x.mean():.4f} / {y.mean():.4f}")
    return cos


def main(argv):
    if len(argv) < 3:
        print(__doc__)
        return 2
    a, b = load(argv[1]), load(argv[2])
    print(f"A {argv[1]}\nB {argv[2]}")
    cos = report(a, b)
    if "--frames" in argv:
        i = argv.index("--frames")
        h, w = int(argv[i + 1]), int(argv[i + 2])
        per = 3 * h * w
        if a.size % per == 0 and b.size % per == 0:
            fa = a.reshape(-1, 3, h, w)
            fb = b.reshape(-1, 3, h, w)
            m = min(len(fa), len(fb))
            print("  per-frame COS (first 6):")
            for k in range(min(6, m)):
                x, y = fa[k].ravel(), fb[k].ravel()
                c = float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12))
                print(f"    frame {k:2d}: {c:.6f}")
    return 0 if cos >= 0.999 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
