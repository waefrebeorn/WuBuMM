#!/usr/bin/env python3
"""1:1 check of the engine's RoPE table against ComfyUI's own PackedLayout.

    /c/AI_NVMe/pi3/venv/Scripts/python.exe tools/h3_rope_check.py

Compares build/c_cos_sin.bin (written by h3vk2_pi_tiled.exe) to
`PackedLayout(text_len=76, latent_t=7, latent_h=16, latent_w=28).position_ids` rotated with the
checkpoint's own `rope.inv_freq`. Passes only at cos >= 0.999999999 with max|d| at float32 trig
noise (~3e-6); anything larger is a real position or frequency difference, not "close enough".

The positions are not a linear index: video rows carry
    t = cursor + FRAME_RESCALE * cumsum(FRAME_PER_TOKEN[k % 5])   (5/3, 1/4/4/4/4)
    h,w = sqrt-area-normalised grid * 32
which is why consecutive video tokens can share a t position and a naive index-based RoPE (the one
that reads as "position = token number") is wrong even though it looks plausible.
"""
import json
import struct
import sys

import numpy as np
import torch

sys.path.insert(0, "C:/AI_NVMe/pi3/ComfyUI_core")
sys.path.insert(0, "D:/engines/ComfyUI")

CKPT = "C:/AI_NVMe/models/h3/minimax_h3_pi2step_f16.safetensors"
TEXT, T, HH, WW = 76, 7, 16, 28
AUDIO_T = 0

def _apply_args():
    global CKPT, TEXT, T, HH, WW, AUDIO_T
    import os
    CKPT = os.environ.get("ROPE_CKPT", CKPT)
    TEXT = int(os.environ.get("ROPE_TEXT", TEXT))
    T = int(os.environ.get("ROPE_T", T))
    HH = int(os.environ.get("ROPE_H", HH))
    WW = int(os.environ.get("ROPE_W", WW))
    AUDIO_T = int(os.environ.get("ROPE_AUDIO_T", AUDIO_T))


def main():
    _apply_args()
    from comfy.ldm.minimax.model import PackedLayout

    lay = PackedLayout(text_len=TEXT, latent_t=T, latent_h=HH, latent_w=WW, audio_t=AUDIO_T)
    pos = lay.position_ids

    f = open(CKPT, "rb")
    n = struct.unpack("<Q", f.read(8))[0]
    hdr = json.loads(f.read(n))
    base = 8 + n
    e = hdr["rope.inv_freq"]
    a, b = e["data_offsets"]
    f.seek(base + a)
    inv = torch.from_numpy(np.frombuffer(f.read(b - a), dtype=np.float32).copy())

    per = pos.unsqueeze(-1) * inv.view(1, 1, -1)          # [S,3,16]
    t_, h_, w_ = per.unbind(dim=1)
    half = torch.cat((t_, h_, w_), dim=-1)                # [S,48]
    fr = torch.cat((half, half), dim=-1)                  # [S,96]
    ref = torch.cat((torch.cos(fr[:, :48]), torch.sin(fr[:, :48])), dim=-1).numpy().astype(np.float32)

    eng = np.fromfile("build/c_cos_sin.bin", dtype=np.float32).reshape(-1, 96)
    m = min(ref.shape[0], eng.shape[0])
    ok = True
    for name, sl in (("cos", slice(0, 48)), ("sin", slice(48, 96))):
        x = ref[:m, sl].ravel().astype(np.float64)
        y = eng[:m, sl].ravel().astype(np.float64)
        cos = float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y)))
        mx = float(np.abs(ref[:m, sl] - eng[:m, sl]).max())
        verdict = "1:1" if (cos >= 0.999999999 and mx < 1e-4) else "MISMATCH"
        ok = ok and verdict == "1:1"
        print(f"  {name}: cos {cos:.15f}  max|d| {mx:.3e}  rows {m}  {verdict}")
    print("  positions: text (i,0,0); video t from FRAME_RESCALE cumsum, h/w area-normalised *32")
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
