#!/usr/bin/env python3
"""Decode an H3 video latent with ComfyUI's FULL VAE wrapper (the only valid reference).

    /c/AI_NVMe/pi3/venv/Scripts/python.exe tools/h3_vae_ref_full.py <latent.bin> <out_prefix>

Why not ViT3DDecoder: the wrapper applies THREE things the bare decoder does not --
`post_quant_conv` (a 24x24 channel mix), the internal latent denormalisation, and the temporal
chunking/padding for T>5. Calling the decoder module directly skips the channel mix and produces
block noise from a perfectly good latent, which is exactly how the VAE was wrongly convicted.

Input is the engine's {int32 seq, 24} + seq*24 floats file (normalised latent).
"""
import json
import struct
import sys

import numpy as np
import torch

sys.path.insert(0, "C:/AI_NVMe/pi3/ComfyUI_core")
CKPT = "C:/AI_NVMe/models/h3/vae/minimax_h3_video_vae_fp16.safetensors"


def main(latent_path, out_prefix):
    from comfy.ldm.minimax.vae import MiniMaxH3VideoVAE

    f = open(CKPT, "rb")
    n = struct.unpack("<Q", f.read(8))[0]
    hdr = json.loads(f.read(n))
    base = 8 + n
    sd = {}
    for k, v in hdr.items():
        if k == "__metadata__":
            continue
        e = v
        a, b = e["data_offsets"]
        f.seek(base + a)
        raw = f.read(b - a)
        dt = {"F16": np.float16, "F32": np.float32}[e["dtype"]]
        sd[k] = torch.from_numpy(np.frombuffer(raw, dtype=dt).astype(np.float32).reshape(e["shape"]).copy())

    vae = MiniMaxH3VideoVAE()
    missing, unexpected = vae.load_state_dict(sd, strict=False)
    keep = [m for m in missing if not m.startswith(("encoder", "quant_conv"))]
    print(f"  loaded: missing {len(missing)} (non-encoder: {len(keep)}) unexpected {len(unexpected)}")
    if keep[:5]:
        print("   relevant missing:", keep[:5])
    vae.eval()

    raw = np.fromfile(latent_path, dtype=np.float32)
    body = raw[2:].reshape(7, 16, 28, 24)
    z = torch.from_numpy(np.ascontiguousarray(body.transpose(3, 0, 1, 2))).unsqueeze(0)
    print(f"  latent [1,24,7,16,28] rms {z.pow(2).mean().sqrt():.4f}")

    with torch.no_grad():
        out = vae.decode(z)
    out = out.float()
    print(f"  reference output {tuple(out.shape)} range [{out.min():.3f}, {out.max():.3f}]")
    arr = out[0].numpy()          # [3, F, H, W]
    arr = arr.transpose(1, 0, 2, 3)
    np.save(out_prefix + "_frames.npy", arr)
    print(f"  wrote {out_prefix}_frames.npy {arr.shape}")
    return 0


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(sys.argv[1], sys.argv[2]))
