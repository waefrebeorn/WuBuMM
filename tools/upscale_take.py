#!/usr/bin/env python3
"""upscale_take.py -- 2x the H3 latent with the shipped latent upscaler, then decode.

    /c/AI_NVMe/pi3/venv/Scripts/python.exe tools/upscale_take.py build/out_car24.bin --factor 2

The engine generates at the model's native 16x28 latent (= 256x448 pixels), which reads as blurry
next to anything modern. `minimax_h3_latent_upscaler_3d_bf16.safetensors` is the official
3D-conv upscaler trained on exactly these latents: blocks at the input size, a trilinear resize,
blocks at the output size, every block conditioned on the scale factor.

Input latent is normalised the way the upscaler expects (it re-applies LATENTS_MEAN/STD
internally, so feed it normalised), output is normalised too and is decoded through the same
full VAE wrapper as tools/make_take.py.
"""
import argparse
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

CKPT = "D:/code/Wan2GP/ckpts/minimax_h3_latent_upscaler_3d_bf16.safetensors"
VAE = "C:/AI_NVMe/models/h3/vae/minimax_h3_video_vae_fp16.safetensors"


def read_safetensors(path, cast_f32=True):
    f = open(path, "rb")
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
        dt = {"F16": np.float16, "F32": np.float32, "BF16": None}[v["dtype"]]
        if v["dtype"] == "BF16":
            u = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
            arr = u.view(np.float32).reshape(v["shape"])
        else:
            arr = np.frombuffer(raw, dtype=dt).astype(np.float32).reshape(v["shape"])
        sd[k] = torch.from_numpy(np.ascontiguousarray(arr).copy())
    f.close()
    return sd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("latent")
    ap.add_argument("--factor", type=int, default=2)
    ap.add_argument("--out", default=None)
    ap.add_argument("--audio", default=None)
    args = ap.parse_args()

    import comfy.ops
    from comfy.ldm.minimax.latent_upscaler import MiniMaxH3LatentUpscaler
    from comfy.ldm.minimax.vae import MiniMaxH3VideoVAE

    vstats = read_safetensors(VAE)
    mean = vstats["latents_mean"].numpy()
    std = vstats["latents_std"].numpy()

    raw = np.fromfile(args.latent, dtype=np.float32)
    body = raw[2:].reshape(7, 16, 28, 24)
    norm = (body - mean.reshape(1, 1, 1, -1)) / std.reshape(1, 1, 1, -1)
    z = torch.from_numpy(np.ascontiguousarray(norm.transpose(3, 0, 1, 2))).unsqueeze(0).float()
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    # manual_cast keeps its weights on CPU and re-casts per op; forcing cuda here produced
    # "Input type cuda.FloatTensor and weight type FloatTensor", so run the upscaler on CPU.
    dev = "cpu"
    up = MiniMaxH3LatentUpscaler(dtype=torch.float32, device=dev, operations=comfy.ops.manual_cast)
    sd = read_safetensors(CKPT)
    miss, unexp = up.load_state_dict(sd, strict=False)
    if miss or unexp:
        print(f"  upscaler: missing {len(miss)} unexpected {len(unexp)}")
        if miss[:3]:
            print("   e.g.", miss[:3])
    up = up.to(dev).eval()
    z = z.to(dev)

    target = (z.shape[2], z.shape[3] * args.factor, z.shape[4] * args.factor)
    print(f"  {tuple(z.shape)} -> {target}")
    with torch.no_grad():
        out = up(z, target)
    print(f"  upscaled rms {out.pow(2).mean().sqrt():.4f}")

    vae = MiniMaxH3VideoVAE()
    miss, unexp = vae.load_state_dict(read_safetensors(VAE), strict=False)
    if miss or unexp:
        print(f"  vae: missing {len(miss)} unexpected {len(unexp)}")
    vae = vae.eval()
    # A 2x latent decodes to 512x896 and the decoder peaks far above 8 GB there (the first full-res
    # block alone is ~20 GB in fp32, which is what segfaulted the first attempt). Decode in
    # overlapping latent tiles the size of the native 16x28 latent and stitch, keeping the inner
    # half of each overlap.
    T, H, W = out.shape[2], out.shape[3], out.shape[4]
    tiles_h = [(0, min(H, 18)), (max(0, H - 18), H)] if H > 20 else [(0, H)]
    tiles_w = [(0, min(W, 31)), (max(0, W - 31), W)] if W > 34 else [(0, W)]
    canvas = None
    for h0, h1 in tiles_h:
        for w0, w1 in tiles_w:
            zt = out[:, :, :, h0:h1, w0:w1]
            with torch.no_grad():
                d = vae.decode(zt)
            d = d.float()[0].numpy().transpose(1, 2, 3, 0)     # [F,H,W,3]
            if canvas is None:
                canvas = np.zeros((d.shape[0], H * 16, W * 16, 3), dtype=np.float32)
            ph, pw = h0 * 16, w0 * 16
            kh = min(256, d.shape[1]) if len(tiles_h) > 1 else d.shape[1]
            kw = min(256, d.shape[2]) if len(tiles_w) > 1 else d.shape[2]
            kh = min(kh, d.shape[1]); kw = min(kw, d.shape[2])
            canvas[:, ph:ph + kh, pw:pw + kw] = d[:, :kh, :kw]
            print(f"  tile lat[{h0}:{h1},{w0}:{w1}] -> px[{ph}:{ph+kh},{pw}:{pw+kw}]")
    frames = canvas.transpose(0, 3, 1, 2)
    print(f"  frames {frames.shape}")

    base = args.out or os.path.splitext(args.latent)[0] + "_up"
    rgb = base + ".rgb"
    np.transpose(np.clip(frames, 0, 1) * 255, (0, 2, 3, 1)).astype(np.uint8).tofile(rgb)
    F, _, H, W = frames.shape
    mp4 = base + "_video.mp4"
    import subprocess
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                    "-s", f"{W}x{H}", "-framerate", "22", "-i", rgb,
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17", mp4], check=True)
    final = mp4
    if args.audio:
        wav = base + ".wav"
        subprocess.run([sys.executable, os.path.join(HERE, "audio_vae_decode.py"),
                        "D:/code/Wan2GP/ckpts/MiniMax-H3-audio_vae_fp32.safetensors",
                        args.audio, wav], check=True)
        final = base + ".mp4"
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", mp4, "-i", wav, "-c:v", "copy",
                        "-c:a", "aac", "-b:a", "128k", "-shortest", final], check=True)
    print(f"  wrote {final}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
