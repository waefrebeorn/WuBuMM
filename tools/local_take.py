#!/usr/bin/env python3
"""local_take.py — one take, end to end, on WuBuMM's own binaries.

    text embeds -> DiT (h3vk2_safetensors.exe) -> x
                -> video VAE (h3_vae_st.exe)      -> patchified [tokens,3072]
                -> temporal plan (h3_vae_frames_c11.exe) -> frames [F,3,256,448]
                -> rgb24 -> mp4 (ffmpeg, container only)

No model file is written, renamed or repaired. Every stage is one of the repo's own C
binaries; python here is only file-format glue between them.

Usage:
  python tools/local_take.py --latent x --out build/local/take01.mp4
  python tools/local_take.py --ckpt C:/AI_NVMe/models/h3/minimax_h3_pi2step_i8.safetensors \
      --text build/text_refined.bin --steps 1 --out build/local/take01.mp4
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VAE_WEIGHTS = os.environ.get(
    "WUBU_VIDEO_VAE",
    "C:/AI_NVMe/pi3/models/vae/minimax_h3_video_vae_int8_convrot.safetensors")


def run(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    return r


def step_dit(ckpt, text, steps, out_x):
    exe = os.path.join(ROOT, "build", "h3vk2_safetensors.exe")
    r = run([exe, ckpt, str(steps), "x", text], cwd=ROOT)
    tail = r.stderr.strip().splitlines()[-3:] + r.stdout.strip().splitlines()[-3:]
    print("DiT rc=%d" % r.returncode)
    for line in tail:
        print("  " + line)
    src = os.path.join(ROOT, "x")
    if r.returncode != 0 or not os.path.exists(src):
        raise SystemExit("DiT failed")
    os.replace(src, out_x)
    return out_x


def read_latent(path):
    raw = np.fromfile(path, dtype=np.float32)
    rows, cols = np.fromfile(path, dtype=np.int32, count=2)
    body = raw[2:]
    if body.size != rows * cols:
        raise SystemExit(f"latent {path}: body {body.size} != {rows}x{cols}")
    return rows, cols, body


def step_vae(latent, out_patch, blocks, gpu=True):
    """GPU decoder first (Vulkan), CPU only as a fallback. The CPU path is 28 s/block = 17 min for
    a take; a 17-minute step in the take loop is the bug, not the baseline."""
    exe = None
    if gpu:
        cand = os.path.join(ROOT, "build", "h3_vae_gpu_v3.exe")
        if os.path.exists(cand):
            exe = cand
    if exe is None:
        exe = os.path.join(ROOT, "build", "h3_vae_st.exe")
    if not os.path.exists(exe):
        raise SystemExit("missing video VAE decoder")
    r = run([exe, VAE_WEIGHTS, latent, out_patch, str(blocks)], cwd=ROOT)
    print("VAE rc=%d  (%s)" % (r.returncode, os.path.basename(exe)))
    for line in (r.stderr + r.stdout).strip().splitlines()[-4:]:
        print("  " + line)
    if r.returncode != 0 or not os.path.exists(out_patch):
        raise SystemExit("VAE decode failed")
    return out_patch


def step_frames(patch, out_f32, T, H, W):
    exe = os.path.join(ROOT, "build", "h3_vae_frames_c11.exe")
    r = run([exe, patch, out_f32, str(T), str(H), str(W)], cwd=ROOT)
    print("frames rc=%d" % r.returncode)
    for line in (r.stderr + r.stdout).strip().splitlines()[-3:]:
        print("  " + line)
    if r.returncode != 0:
        raise SystemExit("frame assembly failed")
    return out_f32


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def f32_to_rgb24(frames_path, H=16, W=28):
    """VAE output is ImageNet-normalised, NOT [-1,1]. The repo's reference conversion is
    pixel = out * STD + MEAN per channel (tools/vae_to_mp4.py). Mapping [-1,1]->[0,255] instead
    put a ~+0.4 DC lift on every channel and read as a washed yellow-green cast; the decode was
    fine, the display transform was wrong."""
    h, w = H * 16, W * 16
    a = np.fromfile(frames_path, dtype=np.float32)
    if a.size % (3 * h * w):
        raise SystemExit(f"frames size {a.size} not a multiple of 3*{h}*{w}")
    F = a.size // (3 * h * w)
    a = a.reshape(F, 3, h, w)
    lo, hi = float(a.min()), float(a.max())
    for c in range(3):
        a[:, c] = a[:, c] * IMAGENET_STD[c] + IMAGENET_MEAN[c]
    a = np.clip(a, 0.0, 1.0) * 255.0
    rgb = np.transpose(a, (0, 2, 3, 1)).astype(np.uint8)
    return rgb, F, (lo, hi)


def motion(rgb):
    if len(rgb) < 2:
        return 0.0
    d = np.abs(rgb[1:].astype(np.int16) - rgb[:-1].astype(np.int16)).mean()
    return float(d)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt")
    ap.add_argument("--text")
    ap.add_argument("--steps", type=int, default=1)
    ap.add_argument("--latent")
    ap.add_argument("--out", required=True)
    ap.add_argument("--blocks", type=int, default=36)
    ap.add_argument("--cpu-vae", action="store_true", help="force the CPU decoder (parity checks)")
    ap.add_argument("--T", type=int, default=7)
    ap.add_argument("--H", type=int, default=16)
    ap.add_argument("--W", type=int, default=28)
    ap.add_argument("--fps", type=int, default=24)
    a = ap.parse_args()

    outdir = os.path.dirname(os.path.abspath(a.out)) or "."
    os.makedirs(outdir, exist_ok=True)
    latent = a.latent
    if not latent:
        if not (a.ckpt and a.text):
            raise SystemExit("give --latent, or --ckpt + --text")
        latent = os.path.join(outdir, "dit_x.bin")
        step_dit(a.ckpt, a.text, a.steps, latent)

    rows, cols, body = read_latent(latent)
    print(f"latent {rows}x{cols}  min {body.min():.3f} max {body.max():.3f} "
          f"mean {body.mean():.3f} std {body.std():.3f} nan {int(np.isnan(body).sum())}")

    patch = os.path.join(outdir, "vae_patch.bin")
    step_vae(latent, patch, a.blocks, gpu=not a.cpu_vae)
    frames_f32 = os.path.join(outdir, "frames.f32")
    step_frames(patch, frames_f32, a.T, a.H, a.W)

    rgb, F, rng = f32_to_rgb24(frames_f32, a.H, a.W)
    h, w = a.H * 16, a.W * 16
    raw_mp4 = os.path.join(outdir, "take_raw.mp4")
    p = subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                        "-s", f"{w}x{h}", "-r", str(a.fps), "-i", "-",
                        "-c:v", "libx264", "-preset", "medium", "-crf", "18",
                        "-pix_fmt", "yuv420p", raw_mp4], input=rgb.tobytes(), capture_output=True)
    if p.returncode != 0:
        raise SystemExit("ffmpeg failed: " + p.stderr.decode()[:400])

    print(f"frames F={F} {w}x{h}  f32 range [{rng[0]:.3f}, {rng[1]:.3f}]  motion {motion(rgb):.2f}")
    print(f"wrote {raw_mp4}  {os.path.getsize(raw_mp4)/1e3:.1f} kB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
