#!/usr/bin/env python3
"""Decode an H3 video latent with ComfyUI's own VAE, as the parity reference.

    python3 tools/h3_vae_ref.py <latent.bin> <out_prefix> [--ckpt path] [--fp16]

Why this exists: both of our C decoders produce a per-16px-patch tile pattern and disagree with each
other at cos 0.79. Before rewriting either, establish what the reference produces from the *same
latent file*: if the reference is smooth, our decoder is the defect; if the reference is tiled too,
the latent itself is bad and the decoder is being blamed for a bad sample.

Writes `<out_prefix>_frames.npy` as float32 [F, 3, 256, 448] in the VAE's own output space
(normalised, not denormalised).
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, "C:/AI_NVMe/pi3/ComfyUI_core")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("latent")
    ap.add_argument("out_prefix")
    ap.add_argument("--ckpt", default="C:/AI_NVMe/models/h3/vae/minimax_h3_video_vae_fp16.safetensors")
    ap.add_argument("--fp16", action="store_true")
    args = ap.parse_args()

    from comfy.ldm.minimax.vae import ViT3DDecoder  # noqa: E402

    with open(args.ckpt, "rb") as f:
        import json
        import struct
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        base = 8 + n
        sd = {}
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            dt = {"F32": np.float32, "F16": np.float16}[v["dtype"]]
            a, b = v["data_offsets"]
            f.seek(base + a)
            arr = np.frombuffer(f.read(b - a), dtype=dt).reshape(v["shape"])
            sd[k] = torch.from_numpy(arr.copy())
    sd = {k[len("decoder."):]: v for k, v in sd.items() if k.startswith("decoder.")}
    print(f"  state_dict: {len(sd)} decoder tensors")

    model = ViT3DDecoder()
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"  missing {len(missing)} unexpected {len(unexpected)}")
    if missing[:5]:
        print("   missing sample:", missing[:5])
    if unexpected[:5]:
        print("   unexpected sample:", unexpected[:5])
    model.eval()

    dtype = torch.float16 if args.fp16 else torch.float32
    model = model.to(dtype)

    raw = np.fromfile(args.latent, dtype=np.float32)
    # What OUR ENGINE actually writes (h3vk2_safetensors_v2.c): int32 {seq, 24} then seq*24 floats,
    # already denormalised (x*std+mean), seq = T*H*W = 3136. It is NOT the 784x96 patchified form -
    # 784*96 == 3136*24, so that guess "fits" and silently scrambles the latent into a checkerboard.
    if raw.size == 3136 * 24 + 2:
        body = raw[2:].reshape(7, 16, 28, 24)
        z = torch.from_numpy(np.ascontiguousarray(body.transpose(3, 0, 1, 2))).to(dtype).unsqueeze(0)
        print(f"  latent [3136,24] -> [1,24,7,16,28] rms {z.float().pow(2).mean().sqrt():.4f}")
    elif raw.size == 784 * 96 + 2:
        body = raw[2:].reshape(7, 8, 14, 24, 2, 2)
        z = body.transpose(3, 0, 1, 4, 2, 5).reshape(24, 7, 16, 28)
        z = torch.from_numpy(np.ascontiguousarray(z)).to(dtype).unsqueeze(0)
        print(f"  latent patchified 784x96 -> [24,7,16,28] rms {z.float().pow(2).mean().sqrt():.4f}")
    else:
        for shape in [(24, 7, 16, 28), (1, 24, 7, 16, 28)]:
            if raw.size == int(np.prod(shape)):
                z = torch.from_numpy(raw.reshape(shape)).to(dtype)
                print(f"  latent {shape} rms {z.float().pow(2).mean().sqrt():.4f}")
                break
        else:
            print(f"  latent has {raw.size} floats - unknown shape")
            return 1

    with torch.no_grad():
        out = model(z if z.dim() == 5 else z.unsqueeze(0))
    print(f"  reference output {tuple(out.shape)} range [{out.min():.3f}, {out.max():.3f}]")
    arr = out.float().cpu().numpy()
    if arr.ndim == 5:
        b, c, t, h, w = arr.shape
        arr = arr.reshape(c * b, t, h, w).transpose(1, 0, 2, 3)
    np.save(args.out_prefix + "_frames.npy", arr)
    print(f"  wrote {args.out_prefix}_frames.npy {arr.shape}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
