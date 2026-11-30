#!/usr/bin/env python3
"""latent_stats.py -- per-frame statistics of an engine latent dump.

    python tools/latent_stats.py build/out_auto.bin --t 37 --h 28 --w 16

The engine writes {seq = T*H*W, 24} f32, already denormalised, ordered [t][h][w][c].
A take that "collapses halfway" is not a decode problem if the latent itself has frames whose
rms is flat or explosive -- this prints the curve so the two can be told apart before anyone
touches a decoder.
"""
from __future__ import annotations

import argparse
import sys

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("latent")
    ap.add_argument("--t", type=int, default=None, help="latent frames (inferred from size if omitted)")
    ap.add_argument("--h", type=int, default=16)
    ap.add_argument("--w", type=int, default=28)
    ap.add_argument("--c", type=int, default=24)
    ap.add_argument("--frames", type=int, default=0, help="print at most N rows (0 = all)")
    a = ap.parse_args()

    raw = np.fromfile(a.latent, dtype=np.float32)
    body = raw[2:]
    per_frame = a.h * a.w * a.c
    t = a.t or (body.size // per_frame)
    body = body[: t * per_frame].reshape(t, a.h, a.w, a.c)
    print(f"{a.latent}: {t} latent frames of {a.h}x{a.w}x{a.c}  (elements {body.size})")

    rows = body.reshape(t, -1)
    rms = np.sqrt((rows ** 2).mean(axis=1))
    mean = rows.mean(axis=1)
    mx = np.abs(rows).max(axis=1)
    nan = np.isnan(rows).sum(axis=1)
    step = 1 if not a.frames or a.frames >= t else max(1, t // a.frames)
    print(" frame   rms     mean     max    nan   d_rms")
    prev = None
    for i in range(0, t, step):
        d = "" if prev is None else f"{rms[i] - prev:+.3f}"
        print(f" {i:5d}  {rms[i]:7.3f} {mean[i]:8.3f} {mx[i]:8.2f} {nan[i]:5d}  {d}")
        prev = rms[i]
    cv = float(rms.std() / (rms.mean() + 1e-9))
    print(f"\n rms across frames: mean {rms.mean():.4f} std {rms.std():.4f} cv {cv:.3f}")
    flat = int((np.abs(np.diff(rms)) < 1e-4).sum())
    print(f" frame-to-frame rms changes <1e-4: {flat}/{max(1, t - 1)}  "
          f"(a high count means the later frames stopped moving = collapsed, not slow)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
