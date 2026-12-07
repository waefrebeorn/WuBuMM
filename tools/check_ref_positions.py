#!/usr/bin/env python3
"""G1 rope-position oracle: recompute ComfyUI PackedLayout position_ids for a config
(text | ref | audio | video) from comfy/ldm/minimax/model.py semantics and compare
against our DiT's H3_DUMP_POS dump (build/c_pos.bin, float32 [total,3] t/h/w).

Config via env: POS_TEXT, POS_REFT (latent T; 0 = no ref), POS_REFH, POS_REFW,
POS_REFVIDEO (0/1), POS_AT (audio latents per channel), POS_LT/LH/LW (target latent).
Independent reimplementation from the Comfy source (model.py: _axis_grid/_frame_grid/
_video_grid/_audio_grid + the segment walk) -- shares no code with the C builder.
"""
import math
import os
import sys

import numpy as np

FPT = (1.0, 4.0, 4.0, 4.0, 4.0)
RESCALE = 5.0 / 3.0


def axis_grid(dim):
    return dim


def grid_hw(lat_h, lat_w):
    lh, lw = lat_h // 2, lat_w // 2
    ratio = math.sqrt(float(lat_h * lat_w))
    h_ratio, w_ratio = lat_h / ratio, lat_w / ratio
    h_grid = (np.arange(lh) * (h_ratio / lh) + (1.0 - h_ratio) / 2.0) * 32.0
    w_grid = (np.arange(lw) * (w_ratio / lw) + (1.0 - w_ratio) / 2.0) * 32.0
    return h_grid, w_grid


def frame_grid(lat_h, lat_w):
    h_grid, w_grid = grid_hw(lat_h, lat_w)
    hh, ww = np.meshgrid(h_grid, w_grid, indexing="ij")
    return np.stack([hh.ravel(), ww.ravel()], axis=1), w_grid


def video_grid(vt, r_frame, cursor):
    n = r_frame.shape[0]
    out = np.zeros((vt * n, 3))
    t = cursor
    for k in range(vt):
        out[k * n:(k + 1) * n, 0] = t
        out[k * n:(k + 1) * n, 1:] = r_frame
        t += RESCALE * FPT[k % 5]
    return out


def audio_grid(cursor, rt, w0, w1):
    out = np.zeros((rt * 2, 3))
    for c in range(2):
        out[c * rt:(c + 1) * rt, 0] = cursor + np.arange(rt)
        out[c * rt:(c + 1) * rt, 2] = w0 if c == 0 else w1
    return out


def main():
    text_len = int(os.environ.get("POS_TEXT", "14"))
    ref_t = int(os.environ.get("POS_REFT", "0"))
    ref_h = int(os.environ.get("POS_REFH", "44"))
    ref_w = int(os.environ.get("POS_REFW", "78"))
    ref_video = os.environ.get("POS_REFVIDEO", "0") == "1"
    audio_t = int(os.environ.get("POS_AT", "37"))
    lat_t = int(os.environ.get("POS_LT", "7"))
    lat_h = int(os.environ.get("POS_LH", "44"))
    lat_w = int(os.environ.get("POS_LW", "78"))

    segs = []
    g = np.zeros((text_len, 3))
    g[:, 0] = np.arange(text_len)
    segs.append(g)

    # target timeline origin: text + ref spans
    cursor = float(text_len)
    if ref_t > 0:
        if ref_video:
            cursor += sum(RESCALE * FPT[k % 5] for k in range(ref_t))
        else:
            cursor += 1.0

    if ref_t > 0:
        r_frame, _ = frame_grid(ref_h, ref_w)
        if ref_video:
            segs.append(video_grid(ref_t, r_frame, float(text_len)))
        else:
            gg = np.empty((r_frame.shape[0], 3))
            gg[:, 0] = float(text_len)
            gg[:, 1:] = r_frame
            segs.append(gg)

    _, w_grid = frame_grid(lat_h, lat_w)
    segs.append(audio_grid(cursor, audio_t, float(w_grid[0]), float(w_grid[-1])))

    frame, _ = frame_grid(lat_h, lat_w)
    segs.append(video_grid(lat_t, frame, cursor))

    want = np.concatenate(segs).astype(np.float32)
    path = sys.argv[1] if len(sys.argv) > 1 else "build/c_pos.bin"
    got = np.fromfile(path, dtype=np.float32).reshape(-1, 3)
    print(f"oracle rows={want.shape[0]} dump rows={got.shape[0]}")
    ok = got.shape == want.shape
    if ok:
        d = np.abs(got - want)
        print(f"max|diff| = {d.max():.6g}  (t-col max {d[:,0].max():.6g}, h {d[:,1].max():.6g}, w {d[:,2].max():.6g})")
        ok = bool(d.max() <= 1e-3)
    print("POSITIONS:", "PASS" if ok else "FAIL")
    if not ok and got.shape == want.shape:
        bad = np.argwhere(np.abs(got - want).max(axis=1) > 1e-3)
        for r in bad[:5]:
            print(f" row {r[0]}: got {got[r[0]]} want {want[r[0]]}")


if __name__ == "__main__":
    main()
