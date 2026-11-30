#!/usr/bin/env python3
"""Stitch decoded tiles into the full frame sequence.

Verified geometry (knowledge/wubumm/vae_tiling_is_mandatory_2026-12-01.md):
  spatial : tiles of 16 tokens = 256 px, overlap 4 tokens = 64 px, split evenly (32 px each side)
  temporal: chunks of 7 tokens = 22 frames, overlap 4 tokens = 16 frames, split evenly (8 each side)
A tile is frame-major: (n_frames, 3, 256, 256).

Usage: h3_stitch_tiles.py <tiledir> <T_latent> <H_latent> <W_latent> <out.f32>
"""
import sys, os
import numpy as np

tiledir = sys.argv[1]
T, H, W = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
outpath = sys.argv[5]

TILE, TOV, CSTEP = 16, 4, 12
CH, COV, TSTEP = 7, 4, 3
# frames produced by CH latent tokens on the 17n+5 lattice
def frames_for(t):
    return (4 * t) - ((4 * t) // 17) * 1 if t < 4 else None
FR_CH = 22          # 7 latent tokens -> 22 frames (measured)
FR_TILE = 256       # px per spatial tile
OVER_PX = 64        # 4 tokens
KEEP = OVER_PX // 2  # 32 px from each side
OVER_FR = 16        # 4 latent tokens -> 16 frames
KEEP_FR = OVER_FR // 2  # 8

h_offs = list(range(0, H - TILE + 1, CSTEP))
t_offs = list(range(0, T - CH + 1, TSTEP))
print(f'tiling {len(t_offs)} temporal x {len(h_offs)} spatial')

wide = None
row_frames = {}
for t0 in t_offs:
    row = None
    for h0 in h_offs:
        p = os.path.join(tiledir, f't{t0}_h{h0}.f32')
        if not os.path.exists(p):
            sys.exit(f'missing tile {p}')
        a = np.fromfile(p, dtype=np.float32).reshape(-1, 3, FR_TILE, FR_TILE)
        if row is None:
            row = a
        else:
            row = np.concatenate([row[:, :, :, :-KEEP], a[:, :, :, KEEP:]], axis=3)
    print(f'  t0={t0}: row {row.shape} (W={row.shape[3]})')
    if wide is None:
        wide = row
    else:
        # temporal stitch: drop KEEP_FR frames from the end of the accumulated clip and the
        # matching KEEP_FR from the start of the new chunk (the chunks overlap by OVER_FR)
        wide = np.concatenate([wide[:, :, :, :][: wide.shape[0] - KEEP_FR], row[KEEP_FR:]], axis=0)
        print(f'    stitched frames -> {wide.shape[0]}')

assert wide.shape[2] == FR_TILE and wide.shape[3] == (len(h_offs) - 1) * (FR_TILE - OVER_PX) + FR_TILE, wide.shape
wide.astype(np.float32).tofile(outpath)
print(f'wrote {outpath}: {wide.shape[0]} frames {wide.shape[2]}x{wide.shape[3]}')
