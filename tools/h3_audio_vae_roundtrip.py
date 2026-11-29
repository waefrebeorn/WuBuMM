#!/usr/bin/env python3
"""Round-trip the H3 audio VAE: synthetic signal -> encoder -> decoder -> compare.

    /c/AI_NVMe/pi3/venv/Scripts/python.exe tools/h3_audio_vae_roundtrip.py

This separates two very different failures that look identical from the outside:
  * if the round trip is faithful, the VAE is fine and the DiT's audio latent is invalid
    (ours is temporally uncorrelated at lag 1, autocorr 0.06 -- i.e. noise);
  * if the round trip is not faithful, the decoder/layout is wrong and no latent would decode.
"""
import json
import os
import struct
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "reference", "ComfyUI-RH-MiniMax-H3",
                                 "minimax_h3_nodes", "vendor"))
from minimax_h3_audio_vae import DacAudioVAE  # noqa: E402

CKPT = "D:/code/Wan2GP/ckpts/MiniMax-H3-audio_vae_fp32.safetensors"
CFG = os.path.join(REPO, "reference", "MiniMax-H3", "audio_vae", "config.json")


def main():
    cfg = json.load(open(CFG))
    kw = dict(vae_latent_channels=cfg["latent_channels"], decoder_dim=cfg["decoder_dim"],
              latent_dim=cfg["latent_dim"], sample_rate=cfg["sampling_rate"])
    model = DacAudioVAE(**kw).eval()
    from safetensors.torch import load_file
    sd = {k: v.float() for k, v in load_file(CKPT).items()
          if k not in ("latents_mean", "latents_std")}
    miss, unexp = model.load_state_dict(sd, strict=False)
    miss = [m for m in miss if "parametrizations" not in m]
    print(f"  loaded {len(sd)} missing {len(miss)} unexpected {len(unexp)}")
    if miss[:4]:
        print("   missing:", miss[:4])

    sr = cfg["sampling_rate"]
    t = np.arange(int(sr * 1.5)) / sr
    sig = (0.5 * np.sin(2 * np.pi * 220 * t) + 0.3 * np.sin(2 * np.pi * 440 * t)
           + 0.2 * np.sin(2 * np.pi * (600 + 300 * t) * t))
    x = torch.from_numpy(sig.astype(np.float32)).view(1, 1, -1)

    with torch.no_grad():
        h = model.encoder(x)
        z = model.mean_proj(h)
        print(f"  latent {tuple(z.shape)} rms {z.pow(2).mean().sqrt():.4f}")
        zz = z.repeat(1, 1, 1)
        out = model.decode(zz)
    y = out.reshape(-1).cpu().numpy()
    n = min(len(y), len(sig))
    a, b = sig[:n], y[:n]
    a = a - a.mean()
    b = b - b.mean()
    corr = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    print(f"  decoded {y.size} samples ({y.size / sr:.2f}s) rms {np.sqrt((y**2).mean()):.4f}")
    print(f"  round-trip correlation with the input: {corr:.6f}")
    print("RESULT:", "VAE ROUND-TRIP OK (the DiT audio latent is the problem)"
          if abs(corr) > 0.9 else "VAE ROUND-TRIP BROKEN (decoder/layout wrong)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
