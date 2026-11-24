#!/usr/bin/env python3
"""Unpack H3 VAE decoder output [N,3072] -> video, ImageNet-denormalized, + frames/mp4.

Matches reference/ComfyUI-RH-MiniMax-H3/.../vae_vit.py::_unpack_tensors_3d:
  per token: (C, pt, ph, pw) = (3, 4, 16, 16)
  token order: (t, h, w)
  video[t*pt + a, h*ph + i, w*pw + j] = patch[t,h,w, c, a, i, j]

Usage: unpack_vae_out.py <bin> <out_prefix> [T,H,W]
"""
import os
import struct
import subprocess
import sys

import numpy as np

PT, PH, PW = 4, 16, 16
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def main():
    src = sys.argv[1]
    prefix = sys.argv[2] if len(sys.argv) > 2 else "build/unpacked"
    grid = sys.argv[3] if len(sys.argv) > 3 else "7,16,28"
    T, H, W = (int(v) for v in grid.split(","))

    with open(src, "rb") as f:
        rows, cols = struct.unpack("ii", f.read(8))
        data = np.frombuffer(f.read(), dtype=np.float32)
    assert data.size == rows * cols, (data.size, rows, cols)
    assert rows == T * H * W, (rows, T * H * W)
    assert cols == 3 * PT * PH * PW, (cols, 3 * PT * PH * PW)

    p = data.reshape(T, H, W, 3, PT, PH, PW)
    video = np.transpose(p, (3, 0, 4, 1, 5, 2, 6)).reshape(3, T * PT, H * PH, W * PW)
    for c in range(3):
        video[c] = video[c] * IMAGENET_STD[c] + IMAGENET_MEAN[c]
    video = np.clip(video, 0.0, 1.0)

    # structure metrics (a real decode must be spatially coherent across tokens)
    v = video[:, 0]

    def corr(a, b):
        a = a.ravel().astype(np.float64) - a.mean()
        b = b.ravel().astype(np.float64) - b.mean()
        return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))

    pm = video.reshape(3, T * PT, H, PH, W, PW)[:, 0].mean(axis=(2, 4))
    print("video %s  mean %.3f std %.3f" % (video.shape, video.mean(), video.std()))
    print("pixel corr dx=1 %.3f dy=1 %.3f dx=8 %.3f | patch-mean neighbour corr %.3f" % (
        corr(v[:, :, :-1], v[:, :, 1:]), corr(v[:, :-1, :], v[:, 1:, :]),
        corr(v[:, :, :-8], v[:, :, 8:]),
        np.corrcoef(pm[0, :, :-1].ravel(), pm[0, :, 1:].ravel())[0, 1]))
    fd = [np.abs(video[:, t + 1] - video[:, t]).mean() for t in range(video.shape[1] - 1)]
    print("mean frame-to-frame diff %.4f" % float(np.mean(fd)))

    raw = prefix + "_raw.f32"
    video.astype(np.float32).tofile(raw)
    u8 = (video * 255.0).round().astype(np.uint8).transpose(1, 2, 3, 0)
    os.makedirs(prefix + "_frames", exist_ok=True)
    from PIL import Image
    for t in sorted({0, u8.shape[0] // 2, u8.shape[0] - 1}):
        Image.fromarray(u8[t]).save("%s_frames/f%02d.png" % (prefix, t))
    rgb = prefix + "_rgb24.raw"
    u8.tofile(rgb)
    mp4 = prefix + ".mp4"
    try:
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                        "-s", "%dx%d" % (u8.shape[2], u8.shape[1]), "-r", "24", "-i", rgb,
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", mp4], check=True)
        os.remove(rgb)
        print("saved %s, %s" % (mp4, prefix + "_frames/"))
    except Exception as exc:
        print("ffmpeg failed: %s (raw %s kept)" % (exc, rgb))


if __name__ == "__main__":
    main()
