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

TILE, TSTEP = 16, 12          # spatial: 16-token tiles, 12-token step (4-token overlap)
CH, CSTEP = 7, 5              # temporal: 7-token chunks, 5-token step (H3V_TOKENS_CHUNK_SIZE)
FR_TILE = 256
OVER_PX = 64
KEEP = OVER_PX // 2           # 32 px each side
MAIN_FR, HELD_FR = 17, 5      # from build/h3_plan_dump.exe 37: split0=raw[3,20), split1=raw[23,28)

h_offs = list(range(0, H - TILE + 1, TSTEP))
t_offs = list(range(0, T - CH + 1, CSTEP))
print(f'{len(t_offs)} temporal chunks x {len(h_offs)} spatial tiles')

# ---- spatial: replicate nihui/h3-ncnn-vulkan src/vae_tiles.cpp (independent implementation of the same
# tiling). Their split_tiles(): stride = tile - overlap, and slack is DISTRIBUTED across tiles
# (overlap_i = overlap + slack/(n-1) + (i < slack%(n-1))). Their copy_tiles(): each tile is copied
# `width = tile.w - overlap_i * scale` wide, and the tile's OWN leading `blend` region is cross-faded
# linearly against the previous tile's tail with weight = x/blend_x -- i.e. a ramp over the full overlap,
# NOT an even split with a hard cut. Our 256/64 constants match their kVaeTile/kVaeTileOverlap.
SCALE = 16   # px per latent token

def split_tiles(size, tile=16, overlap=4):
    if size <= tile:
        return [(0, tile, 0)]
    stride = tile - overlap
    n = 1 + (size - tile + stride - 1) // stride
    slack = tile + (n - 1) * stride - size
    tiles, start = [], 0
    for i in range(n):
        ov = overlap + slack // (n - 1) + (1 if i < slack % (n - 1) else 0) if i + 1 < n else 0
        tiles.append((start, tile, ov))
        start += tile - ov
    return tiles

vcuts = split_tiles(H)
print('vertical tiles:', vcuts)

def assemble_row(parts, vcuts_for_this_row):
    """parts[ty] = (frames, 3, 256, 256). The H (token) axis of a tile frame is axis 2, NOT axis 3:
    a reference wide decode of 7x28x16 prints (22, 448, 256, 3) = (frames, H_px, W_px, C), so stitching
    tiles along the 28-token axis grows axis 2 to 448 and leaves axis 3 at 256. Getting this backwards
    yields arrays with the SAME element count and a meaningless cosine -- which is exactly how a false
    0.999964 got reported earlier."""
    nfr = parts[0].shape[0]
    out = np.zeros((nfr, 3, H * SCALE, W * SCALE), np.float32)
    for ty, (start, _tile, ov) in enumerate(vcuts_for_this_row):
        a = parts[ty]
        width = a.shape[2] - ov * SCALE           # rows this tile contributes (its own overlap excluded)
        start_y = start * SCALE
        blend_y = 0 if ty == 0 else vcuts_for_this_row[ty - 1][2] * SCALE
        out[:, :, start_y:start_y + width, :] = a[:, :, :width, :]
        if blend_y:
            left = parts[ty - 1]
            prev_tail = left[:, :, left.shape[2] - blend_y:, :]
            cur_head = a[:, :, :blend_y, :]
            w = np.arange(blend_y, dtype=np.float32) / blend_y
            blended = prev_tail * (1.0 - w)[None, None, :, None] + cur_head * w[None, None, :, None]
            out[:, :, start_y:start_y + blend_y, :] = blended
    return out

rows = []
for t0 in t_offs:
    parts = []
    for h0, (_s, _t, _o) in zip(h_offs, vcuts):
        p = os.path.join(tiledir, f't{t0}_h{h0}.f32')
        if not os.path.exists(p):
            sys.exit(f'missing tile {p}')
        parts.append(np.fromfile(p, dtype=np.float32).reshape(-1, 3, FR_TILE, FR_TILE))
    row = assemble_row(parts, vcuts)
    need = MAIN_FR + HELD_FR
    if row.shape[0] < need:
        sys.exit(f'chunk t0={t0}: {row.shape[0]} frames, need {need} ([main|held] contract)')
    print(f'  t0={t0}: {row.shape[0]} frames -> {row.shape[2]}x{row.shape[3]}')
    rows.append(row)

# ---- temporal: plan-driven assembly. Every tile holds [17 main | 5 held]; a non-final chunk's held
# frames are blend material for the NEXT chunk's first 5 frames (plan blend_frames=5), and the final
# chunk's held split is output. 17*6 + 22 = 124 = the plan's frame count.
out = [rows[0][:MAIN_FR]]
prev_held = rows[0][MAIN_FR:MAIN_FR + HELD_FR]
for i in range(1, len(rows)):
    main = rows[i][:MAIN_FR].copy()
    n = min(HELD_FR, main.shape[0])
    for k in range(n):
        t = (k + 0.5) / n            # linear cross-fade across the blend window
        main[k] = (1.0 - t) * prev_held[k] + t * main[k]
    out.append(main)
    prev_held = rows[i][MAIN_FR:MAIN_FR + HELD_FR]
out.append(rows[-1][MAIN_FR:MAIN_FR + HELD_FR])

clip = np.concatenate(out, axis=0)
print(f'assembled {clip.shape[0]} frames (plan expects 124 for T=37)')
clip.astype(np.float32).tofile(outpath)
print(f'wrote {outpath}: {clip.shape[0]} frames {clip.shape[2]}x{clip.shape[3]}')
