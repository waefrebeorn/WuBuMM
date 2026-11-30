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
AUDIO_ROWS = int(os.environ.get("H3_AUDIO_ROWS", "84"))
AUDIO_FRAMES = AUDIO_ROWS // 2
# The latent grid must describe the take being built, not a remembered default. --h/--w change the token count and
# therefore every position in this table, so a hardcoded 16x28 silently writes correct-looking rope for the WRONG
# geometry (it made a 20x36 take fail with "table too short" while blaming the audio rows). h3_take exports both.
LATENT_H = int(os.environ.get("H3_LATENT_H", "16"))
LATENT_W = int(os.environ.get("H3_LATENT_W", "28"))


def main():
    src = os.path.join(REPO, "build", "c_cos_sin.bin")
    if not os.path.exists(src):
        print("missing %s -- run the engine once first" % src)
        return 2
    tbl = np.fromfile(src, dtype=np.float32)
    total = tbl.size // 96
    # derive the text length from the table the engine just wrote, so a different prompt
    # length needs no edits: total = text + audio + video
    video = int(os.environ.get("H3_VIDEO_PATCHES", "784"))
    text_len = total - AUDIO_ROWS - video
    print(f"  existing table: {total} tokens x 96 -> text_len {text_len}")
    if text_len < 0:
        print(f"  table too short: total {total} tokens vs audio {AUDIO_ROWS} + video {video}. "
              f"This usually means --skip-te reused a table written for a DIFFERENT geometry "
              f"(latent {LATENT_H}x{LATENT_W}). Re-run the take without --skip-te.")
        return 2

    frame, w_grid = _frame_grid(LATENT_H, LATENT_W)
    w_lo, w_hi = float(np.asarray(w_grid).ravel()[0]), float(np.asarray(w_grid).ravel()[-1])
    print(f"  w_grid extremes: {w_lo} / {w_hi}")

    inv_freq = np.array([1.0 / (10000.0 ** (i / 16.0)) for i in range(16)], dtype=np.float64)
    base = float(text_len)
    for q in range(AUDIO_ROWS):
        ch = 0 if q < AUDIO_FRAMES else 1
        frame_i = q % AUDIO_FRAMES
        pos = np.array([base + frame_i, 0.0, w_lo if ch == 0 else w_hi], dtype=np.float64)
        ang = (pos[:, None] * inv_freq[None, :]).reshape(-1)   # [48] = axis*16 + f
        tbl[(text_len + q) * 96:(text_len + q) * 96 + 48] = np.cos(ang)
        tbl[(text_len + q) * 96 + 48:(text_len + q) * 96 + 96] = np.sin(ang)

    out = os.path.join(REPO, "build", "c_cos_sin_spec.bin")
    tbl.tofile(out)
    print(f"  wrote {out} ({tbl.size} floats), audio rows {text_len}..{text_len + AUDIO_ROWS - 1} rewritten")
    return 0


if __name__ == "__main__":
    sys.exit(main())
