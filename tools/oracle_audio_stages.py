#!/usr/bin/env python3
"""Oracle stage dumps for the H3 audio VAE decoder (ch0): dec_in_proj, conv_pre,
per-stage upsample + resblock-sum outputs, final out. Mirrors audio_vae_decode.py
loading (weight_norm pair mapping) exactly."""
import json
import os
import struct
import sys

import numpy as np
import torch
from safetensors import safe_open

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "reference", "ComfyUI-RH-MiniMax-H3",
                                 "minimax_h3_nodes", "vendor"))
from minimax_h3_audio_vae import DacAudioVAE  # noqa: E402

OUT = "C:/HOT/cache/audstages"
os.makedirs(OUT, exist_ok=True)


def save(name, t):
    a = t.detach().float().cpu().numpy()
    a.astype(np.float32).tofile(os.path.join(OUT, "orc_" + name + ".f32"))
    print("%s %s rms=%.6f" % (name, a.shape, float(np.sqrt((a.astype(np.float64) ** 2).mean()))))


def main():
    vae_path, lat_path = sys.argv[1], sys.argv[2]
    device = torch.device("cpu")
    dtype = torch.float32
    f = safe_open(vae_path, framework="pt")
    kw = {"vae_latent_channels": 32, "decoder_dim": 1024, "latent_dim": 2048, "sample_rate": 32000}
    model = DacAudioVAE(**kw).to(device, dtype).eval()
    sd = {}
    for k in f.keys():
        if k in ("latents_mean", "latents_std") or k.startswith("encoder."):
            continue
        t = f.get_tensor(k)
        if t.dtype != torch.float32:
            t = t.float()
        if k.endswith(".weight_g"):
            k = k[:-len("weight_g")] + "parametrizations.weight.original0"
        elif k.endswith(".weight_v"):
            k = k[:-len("weight_v")] + "parametrizations.weight.original1"
        sd[k] = t.to(device, dtype)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    missing = [k for k in missing if not k.startswith("encoder.")]
    print("missing(non-enc)=%d unexpected=%d" % (len(missing), len(unexpected)))
    cfg = json.load(open(os.path.join(REPO, "reference", "MiniMax-H3", "audio_vae", "config.json")))
    mean = torch.tensor(cfg["latents_mean"], device=device).view(1, -1, 1)
    std = torch.tensor(cfg["latents_std"], device=device).view(1, -1, 1)

    with open(lat_path, "rb") as fh:
        rows, cols = struct.unpack("ii", fh.read(8))
        z = np.frombuffer(fh.read(), dtype=np.float32).reshape(rows, cols)
    frames = rows // 2
    zt = torch.from_numpy(np.ascontiguousarray(z[:frames].T)).unsqueeze(0)  # ch0 [1,32,F]
    zt = zt * std + mean

    with torch.no_grad():
        x = model.dec_in_proj(zt)
        save("decin", x)
        d = model.decoder
        x = d.conv_pre(x)
        save("convpre", x)
        for i, up in enumerate(d.ups):
            x = up[0](x)
            save("up%d" % i, x)
            xs = d.resblocks[i * 3](x)
            for j in range(1, 3):
                xs = xs + d.resblocks[i * 3 + j](x)
            x = xs / 3
            save("stage%d" % i, x)
        x = d.activation_post(x)
        save("postact", x)
        x = d.conv_post(x)
        save("convpost", x)
        x = torch.clamp(x, -1.0, 1.0)
        save("out", x)


if __name__ == "__main__":
    main()
