#!/usr/bin/env python3
"""Build H3 spec rotary tables for WuBuMM's packed text+audio+video sequence.

Writes build/c_cos_sin_spec.bin as [TOK,96] f32: [cos(angles 48), sin(angles 48)].
Uses MiniMax-H3 layout: text rows (i,0,0), channel-major stereo audio rows
(text_len+i,0,w0/w1), video rows (text_len+cumulative frame spans, hh, ww).
"""
import math
import struct
import numpy as np

MODEL = r"D:\code\Wan2GP\models\minimax_h3\MiniMax-H3-FL2VA-pruned_rank8_int8_convrot.safetensors"
TEXT = 100
LATENT_T, LATENT_H, LATENT_W = 7, 16, 28
AUDIO_T = 42
A_ROWS = 2 * AUDIO_T
NPATCH = LATENT_T * (LATENT_H // 2) * (LATENT_W // 2)
TOK = TEXT + A_ROWS + NPATCH

FRAME_PER_TOKEN = (1, 4, 4, 4, 4)
FRAME_RESCALE = 5.0 / 3.0


def axis_from_sqrt_area(dim, patch, area):
    ratio = dim / area
    n = dim // patch
    step = ratio / n
    base = (1.0 - ratio) / 2.0
    return [(i * step + base) * 32.0 for i in range(n)]


def main():
    area = math.sqrt(LATENT_H * LATENT_W)
    h_axis = axis_from_sqrt_area(LATENT_H, 2, area)
    w_axis = axis_from_sqrt_area(LATENT_W, 2, area)
    spans = [FRAME_RESCALE * FRAME_PER_TOKEN[k % 5] for k in range(LATENT_T)]
    times = []
    acc = float(TEXT)
    for s in spans:
        times.append(acc)
        acc += s
    positions = [(float(i), 0.0, 0.0) for i in range(TEXT)]
    positions += [(float(TEXT + i), 0.0, w_axis[0]) for i in range(AUDIO_T)]
    positions += [(float(TEXT + i), 0.0, w_axis[-1]) for i in range(AUDIO_T)]
    for t in times:
        for hh in h_axis:
            for ww in w_axis:
                positions.append((t, hh, ww))
    assert len(positions) == TOK, (len(positions), TOK)

    with open(MODEL, "rb") as f:
        hl = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hl))
        base = 8 + hl
        ti = hdr["rope.inv_freq"]
        a, b = ti["data_offsets"]
        f.seek(base + a)
        inv = np.frombuffer(f.read(b - a), dtype=np.float32).copy()
    pos = np.asarray(positions, dtype=np.float32)
    angles = (pos[:, :, None] * inv[None, None, :]).reshape(TOK, 48)
    cs = np.concatenate([np.cos(angles), np.sin(angles)], axis=1).astype(np.float32)
    cs.tofile("build/c_cos_sin_spec.bin")
    print(f"spec rope: {TOK} tokens, w_axis=({w_axis[0]:.3f},{w_axis[-1]:.3f}), "
          f"video t={times[:3]} ... rms={float(np.sqrt((cs*cs).mean())):.3f}")


if __name__ == "__main__":
    import json
    main()
