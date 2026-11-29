#!/usr/bin/env python3
"""Build the spec-compliant rotary table for the packed H3 sequence (audio rows only).

    python tools/build_spec_rope.py

The engine writes build/c_cos_sin.bin every run. This rewrites ONLY the audio rows to the
positions comfy/ldm/minimax/model.py::_audio_grid gives them:

    base = text_len                      (the timeline cursor)
    rows 0 .. t-1     (stereo ch0) : (t = base + frame, h = 0, w = w_grid[0])
    rows t .. 2t-1    (stereo ch1) : (t = base + frame, h = 0, w = w_grid[-1])

with w_grid from _frame_grid(latent_h, latent_w). Video and text rows are copied verbatim, so
the part that already works cannot regress. Output: build/c_cos_sin_spec.bin, consumed by the
engine when H3_SPEC_ROPE=1.

Why: giving the audio rows the video's spatial RoPE leaves their hidden states temporally
decorrelated (measured lag-1 autocorrelation 0.98 at the head input, -0.02 at its output), which
decodes to a DC ring instead of audio.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, "C:/AI_NVMe/pi3/ComfyUI_core")
from comfy.ldm.minimax.model import _frame_grid  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)

TEXT_LEN = 76
AUDIO_ROWS = 84
AUDIO_FRAMES = AUDIO_ROWS // 2
LATENT_H, LATENT_W = 16, 28


def main():
    src = os.path.join(REPO, "build", "c_cos_sin.bin")
    if not os.path.exists(src):
        print("missing %s -- run the engine once first" % src)
        return 2
    tbl = np.fromfile(src, dtype=np.float32)
    total = tbl.size // 96
    print(f"  existing table: {total} tokens x 96")
    if total < TEXT_LEN + AUDIO_ROWS:
        print("  table too short for text+audio rows")
        return 2

    frame, w_grid = _frame_grid(LATENT_H, LATENT_W)
    w_lo, w_hi = float(np.asarray(w_grid).ravel()[0]), float(np.asarray(w_grid).ravel()[-1])
    print(f"  w_grid extremes: {w_lo} / {w_hi}")

    inv_freq = np.array([1.0 / (10000.0 ** (i / 16.0)) for i in range(16)], dtype=np.float64)
    base = float(TEXT_LEN)
    for q in range(AUDIO_ROWS):
        ch = 0 if q < AUDIO_FRAMES else 1
        frame_i = q % AUDIO_FRAMES
        pos = np.array([base + frame_i, 0.0, w_lo if ch == 0 else w_hi], dtype=np.float64)
        ang = (pos[:, None] * inv_freq[None, :]).reshape(-1)   # [48] = axis*16 + f
        tbl[(TEXT_LEN + q) * 96:(TEXT_LEN + q) * 96 + 48] = np.cos(ang)
        tbl[(TEXT_LEN + q) * 96 + 48:(TEXT_LEN + q) * 96 + 96] = np.sin(ang)

    out = os.path.join(REPO, "build", "c_cos_sin_spec.bin")
    tbl.tofile(out)
    print(f"  wrote {out} ({tbl.size} floats), audio rows {TEXT_LEN}..{TEXT_LEN + AUDIO_ROWS - 1} rewritten")
    return 0


if __name__ == "__main__":
    sys.exit(main())
