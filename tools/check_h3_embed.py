"""Is the engine's packed embedding (block-0 input) the reference's?

video rows = video_patch_proj(x), audio rows = audio_patch_proj(audio_x), both plain nn.Linear in the
reference (_impl.py:1341,1348). If this stage already differs, no amount of block-level work matters.
"""
import json
import sys

import numpy as np
import torch

sys.path.insert(0, "tools")
from ref_h3_oracle import Ckpt  # header+seek reader; safetensors mmap segfaults on this file

P = "build/_ref_h3"
H = 5376
meta = json.load(open(f"{P}_meta.json"))
x = np.fromfile(f"{P}_x.f32", dtype=np.float32).reshape(meta["seq_len"], 96)
ax = np.fromfile(f"{P}_audio_x.f32", dtype=np.float32).reshape(meta["seq_len"], 32)
emb = np.fromfile("build/_cmp_embed.f32", dtype=np.float32).reshape(47, H)

ck = Ckpt("D:/models/h3/minimax_h3_pi4step_f16.safetensors")


def linear(rows, wkey, bkey):
    w = ck.get(wkey).numpy().astype(np.float32)
    b = ck.get(bkey).numpy().astype(np.float32)
    return (rows @ w.T + b).astype(np.float32)


vid = linear(x[np.array(meta["img_pos"])], "video_patch_proj.weight", "video_patch_proj.bias")
aud = linear(ax[np.array(meta["audio_pos"])], "audio_patch_proj.weight", "audio_patch_proj.bias")

for name, want, got in (("audio rows 8..33", aud, emb[8:34]), ("video rows 34..46", vid, emb[34:47])):
    cos = float(got.ravel() @ want.ravel() / (np.linalg.norm(got) * np.linalg.norm(want) + 1e-30))
    rms_g, rms_w = float(np.sqrt((got ** 2).mean())), float(np.sqrt((want ** 2).mean()))
    print(f"{name}: cos {cos:.9f}  max|diff| {np.abs(got - want).max():.4g}  "
          f"rms {rms_g:.4f} vs {rms_w:.4f}")

# text rows come from condition_rows (refiner); its own gate is check_h3_refiner.py
txt = emb[:8]
print(f"text rows 0..7 rms {np.sqrt((txt ** 2).mean()):.4f} (refiner gate: cos 0.99987)")
