#!/usr/bin/env python3
"""make_take.py -- one command from an engine latent dump to a watchable mp4.

    /c/AI_NVMe/pi3/venv/Scripts/python.exe tools/make_take.py build/out_car16.bin [--audio build/audio_car16.bin]

Does the four things that were being done by hand every take, in the one order that is correct:
  1. denormalise-aware normalisation: the engine writes the latent already denormalised with the
     VAE's latents_mean/std, and ComfyUI's VAE wrapper denormalises again internally -- feeding
     it the engine file directly double-denormalises and clips to white.
  2. decode with the FULL MiniMaxH3VideoVAE wrapper (post_quant_conv + temporal chunking), never
     the bare ViT3DDecoder.
  3. decode the audio with the weight_norm-correct loader (see tools/audio_vae_decode.py: the
     old loader dropped every decoder conv and emitted a constant tone).
  4. mux 22 video frames at 22 fps with the 2ch 32 kHz audio.
"""
import argparse
import json
import os
import struct
import subprocess
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, "C:/AI_NVMe/pi3/ComfyUI_core")

VAE = "C:/AI_NVMe/models/h3/vae/minimax_h3_video_vae_fp16.safetensors"
AUDIO_VAE = "D:/code/Wan2GP/ckpts/MiniMax-H3-audio_vae_fp32.safetensors"
# Only the default GRID is a default; the channel count is a property of the VAE and is read
# from it (latents_mean has one entry per latent channel), never assumed.
LATENT_H, LATENT_W = 16, 28


def vae_stats():
    f = open(VAE, "rb")
    n = struct.unpack("<Q", f.read(8))[0]
    hdr = json.loads(f.read(n))
    base = 8 + n
    out = {}
    for k in ("latents_mean", "latents_std"):
        e = hdr[k]
        a, b = e["data_offsets"]
        f.seek(base + a)
        raw = f.read(b - a)
        dt = {"F16": np.float16, "F32": np.float32}[e["dtype"]]
        out[k] = np.frombuffer(raw, dtype=dt).astype(np.float32)
    f.close()
    return out["latents_mean"], out["latents_std"]


def load_vae(dtype=torch.float32):
    from comfy.ldm.minimax.vae import MiniMaxH3VideoVAE
    f = open(VAE, "rb")
    n = struct.unpack("<Q", f.read(8))[0]
    hdr = json.loads(f.read(n))
    base = 8 + n
    sd = {}
    np_t = np.float16 if dtype == torch.float16 else np.float32
    for k, v in hdr.items():
        if k == "__metadata__":
            continue
        a, b = v["data_offsets"]
        f.seek(base + a)
        raw = f.read(b - a)
        dt = {"F16": np.float16, "F32": np.float32}[v["dtype"]]
        sd[k] = torch.from_numpy(np.frombuffer(raw, dtype=dt).astype(np_t).reshape(v["shape"]).copy()).to(dtype)
    f.close()
    vae = MiniMaxH3VideoVAE()
    missing, unexpected = vae.load_state_dict(sd, strict=False)
    if missing or unexpected:
        print(f"  WARNING vae load: missing {len(missing)} unexpected {len(unexpected)}")
    return vae.eval().to(dtype)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("latent")
    ap.add_argument("--audio", default=None, help="audio latent dump from the same run")
    ap.add_argument("--out", default=None)
    ap.add_argument("--fps", type=int, default=22)
    ap.add_argument("--h", type=int, default=LATENT_H, help="latent height (default 16 -> 256 px)")
    ap.add_argument("--w", type=int, default=LATENT_W, help="latent width  (default 28 -> 448 px)")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"],
                    help="cuda decodes with fp16 weights (5.2 GB fits an 8 GB card); cpu is the "
                         "fp32 reference path and is ~20x slower")
    ap.add_argument("--no-tiling", action="store_true",
                    help="disable the VAE's spatial decode tiling (tile 256 / overlap 64). On a "
                         "256x448 take the untiled path has no seams to hide flat gradients behind")
    args = ap.parse_args()
    dev = torch.device(args.device)
    dtype = torch.float16 if args.device == "cuda" else torch.float32

    mean, std = vae_stats()
    raw = np.fromfile(args.latent, dtype=np.float32)
    rows = raw.size - 2
    latent_c = int(mean.size)          # 24 for H3; asked of the VAE, not typed here
    if rows % (args.h * args.w * latent_c):
        raise SystemExit(f"latent has {rows} values after the 2-word header, which is not a whole "
                         f"number of {args.h}x{args.w}x{latent_c} patches -- wrong --h/--w or wrong VAE")
    t_lat = rows // (args.h * args.w * latent_c)
    body = raw[2:].reshape(t_lat, args.h, args.w, latent_c)
    # engine file is denormalised; undo it so the wrapper's internal denorm is applied once
    norm = (body - mean.reshape(1, 1, 1, -1)) / std.reshape(1, 1, 1, -1)
    print(f"  latent {args.latent}: normalised rms {np.sqrt((norm ** 2).mean()):.4f}")

    vae = load_vae(dtype).to(dev)
    if args.no_tiling:
        vae.tiling = False
    z = torch.from_numpy(np.ascontiguousarray(norm.transpose(3, 0, 1, 2))).unsqueeze(0).to(dev).to(dtype)
    with torch.no_grad():
        out = vae.decode(z).float()[0].cpu().numpy()          # [3, F, H, W] in [0,1]
    frames = out.transpose(1, 0, 2, 3)
    print(f"  video {frames.shape} range [{frames.min():.3f}, {frames.max():.3f}]")

    base = args.out or os.path.splitext(args.latent)[0] + "_take"
    raw_path = base + ".rgb"
    np.transpose(np.clip(frames, 0, 1) * 255, (0, 2, 3, 1)).astype(np.uint8).tofile(raw_path)
    mp4 = base + "_video.mp4"
    F, _, H, W = frames.shape
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                    "-s", f"{W}x{H}", "-framerate", str(args.fps), "-i", raw_path,
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17", mp4], check=True)

    final = mp4
    if args.audio:
        wav = base + ".wav"
        subprocess.run([sys.executable, os.path.join(HERE, "audio_vae_decode.py"),
                        AUDIO_VAE, args.audio, wav], check=True)
        final = base + ".mp4"
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", mp4, "-i", wav,
                        "-c:v", "copy", "-c:a", "aac", "-b:a", "128k", "-shortest", final], check=True)
    print(f"  wrote {final}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
