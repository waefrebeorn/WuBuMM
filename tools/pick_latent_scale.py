#!/usr/bin/env python3
"""Pick the latent output scale that decodes best, by measurement rather than by eye.

    /c/AI_NVMe/pi3/venv/Scripts/python.exe tools/pick_latent_scale.py build/out_sr8.bin

The sampler does not converge to unit-variance latents for short schedules (8 steps lands at
rms ~1.5 against the ~1.0 the VAE was trained on), and an over-scaled latent decodes blown out
and flat. This sweeps a few scales through the FULL reference VAE wrapper, scores each by
Laplacian variance (focus) and clipped-pixel fraction (exposure), and reports the winner.

Writes <out>_best_frames.npy with the winning decode, so downstream muxing needs no guesswork.
"""
import json
import os
import struct
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, "C:/AI_NVMe/pi3/ComfyUI_core")
sys.path.insert(0, HERE)

VAE = "C:/AI_NVMe/models/h3/vae/minimax_h3_video_vae_fp16.safetensors"
SCALES = (1.0, 1.25, 1.5, 1.75, 2.0)   # z/s, so s>1 cools a hot latent


def load_latent(path):
    raw = np.fromfile(path, dtype=np.float32)
    body = raw[2:].reshape(7, 16, 28, 24)
    return np.ascontiguousarray(body.transpose(3, 0, 1, 2))


def main(latent_path):
    from comfy.ldm.minimax.vae import MiniMaxH3VideoVAE

    f = open(VAE, "rb")
    n = struct.unpack("<Q", f.read(8))[0]
    hdr = json.loads(f.read(n))
    base = 8 + n
    sd = {}
    for k, v in hdr.items():
        if k == "__metadata__":
            continue
        a, b = v["data_offsets"]
        f.seek(base + a)
        raw = f.read(b - a)
        dt = {"F16": np.float16, "F32": np.float32}[v["dtype"]]
        sd[k] = torch.from_numpy(np.frombuffer(raw, dtype=dt).astype(np.float32).reshape(v["shape"]).copy())
    vae = MiniMaxH3VideoVAE()
    vae.load_state_dict(sd, strict=False)
    vae.eval()

    z = load_latent(latent_path)
    rms = float(np.sqrt((z ** 2).mean()))
    print(f"  latent rms {rms:.4f}")

    def lap_var(frame):        # frame [3,H,W] float
        g = frame.mean(0)
        k = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float64)
        from numpy.lib.stride_tricks import sliding_window_view
        w = sliding_window_view(g, (3, 3))
        return float((w * k).sum(axis=(-1, -2)).var())

    best = None
    for s in SCALES:
        zz = torch.from_numpy(np.ascontiguousarray(z / s)).unsqueeze(0)
        with torch.no_grad():
            out = vae.decode(zz).float()[0].numpy()      # [3,F,H,W]
        frames = out.transpose(1, 0, 2, 3)
        focus = float(np.mean([lap_var(frames[i]) for i in range(0, frames.shape[0], 4)]))
        clipped = float(np.mean((frames <= 0.002) | (frames >= 0.998)))
        contrast = float(frames.std())
        score = focus * (1.0 - min(clipped, 0.9))
        print(f"  scale {s:.2f}: focus {focus:.5f} clipped {clipped*100:.1f}% contrast {contrast:.3f} -> {score:.5f}")
        if best is None or score > best[0]:
            best = (score, s, frames)
    print(f"  BEST scale {best[1]:.2f}")
    np.save(latent_path.replace(".bin", "") + "_best_frames.npy", best[2])
    return 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(sys.argv[1]))
