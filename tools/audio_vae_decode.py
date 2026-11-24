#!/usr/bin/env python3
"""Decode an H3 audio latent with the release BigVGAN audio VAE (vendor code).

Latent layout (engine dump): [84, 32] f32 with an 8-byte (rows, cols) header =
2 audio channels x 42 latent frames (channel-major), 32 latent channels each.
Denormalize with the checkpoint's latents_mean/std, then decode each channel.

Usage: audio_vae_decode.py <audio_vae.safetensors> <latent.bin> <out.wav>
"""
import json
import os
import struct
import sys
import wave

import numpy as np
import torch
from safetensors import safe_open

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "reference", "ComfyUI-RH-MiniMax-H3",
                                 "minimax_h3_nodes", "vendor"))

from minimax_h3_audio_vae import DacAudioVAE  # noqa: E402


def main():
    vae_path, lat_path, out_wav = sys.argv[1:4]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float32

    f = safe_open(vae_path, framework="pt")
    meta = json.loads(f.metadata()["minimax_h3_audio_vae"])
    kw = dict(meta["kwargs"])
    print("audio VAE kwargs:", kw)
    model = DacAudioVAE(**kw).to(device, dtype).eval()

    # The checkpoint stores materialized conv weights (weight_norm already
    # folded); the vendor module uses torch parametrizations. Remove them so the
    # plain `*.weight` keys load, otherwise every conv keeps its random init.
    from torch.nn.utils.parametrize import remove_parametrizations
    removed = 0
    for _name, mod in list(model.named_modules()):
        params = getattr(mod, "parametrizations", None)
        if params is not None and hasattr(params, "weight"):
            try:
                remove_parametrizations(mod, "weight")
                removed += 1
            except Exception:
                pass
    print("removed weight parametrizations: %d" % removed)

    sd = {}
    for k in f.keys():
        t = f.get_tensor(k)
        if k in ("latents_mean", "latents_std") or "parametrizations" in k:
            continue
        if t.dtype != torch.float32:
            t = t.float()
        sd[k] = t.to(device, dtype)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    missing = [k for k in missing if not k.startswith("encoder.")]
    unexpected = [k for k in unexpected if not k.startswith("encoder.")]
    print("loaded=%d missing(non-encoder)=%d unexpected(non-encoder)=%d" % (
        len(sd), len(missing), len(unexpected)))
    if missing:
        print("MISSING:", missing[:8])

    mean = torch.tensor(meta["latents_mean"], device=device).view(1, -1, 1)
    std = torch.tensor(meta["latents_std"], device=device).view(1, -1, 1)

    with open(lat_path, "rb") as fh:
        rows, cols = struct.unpack("ii", fh.read(8))
        z = np.frombuffer(fh.read(), dtype=np.float32).reshape(rows, cols)
    n_ch = meta.get("output_channel", 2)
    frames = rows // n_ch
    print("audio latent [%d, %d]: %d ch x %d frames, range [%.3f, %.3f]" % (
        rows, cols, n_ch, frames, z.min(), z.max()))

    waves = []
    with torch.no_grad():
        for c in range(n_ch):
            zc = z[c * frames:(c + 1) * frames].T  # [32, frames]
            zt = torch.from_numpy(np.ascontiguousarray(zc)).to(device, dtype).unsqueeze(0)
            zt = zt * std + mean
            out = model.decode(zt)
            w = out.reshape(-1).float().cpu().numpy()
            waves.append(w)
            print("ch%d: %d samples (%.2fs) rms %.4f" % (c, w.size, w.size / meta["sample_rate"], float(np.sqrt((w ** 2).mean()))))

    n = min(w.size for w in waves)
    stereo = np.stack([w[:n] for w in waves], axis=1)
    peak = float(np.abs(stereo).max())
    if peak > 0:
        stereo = stereo / peak * 0.98
    pcm = (stereo * 32767.0).astype(np.int16)
    with wave.open(out_wav, "wb") as w:
        w.setnchannels(stereo.shape[1])
        w.setsampwidth(2)
        w.setframerate(int(meta["sample_rate"]))
        w.writeframes(pcm.tobytes())
    print("wrote %s (%d samples @ %d Hz)" % (out_wav, n, meta["sample_rate"]))


if __name__ == "__main__":
    main()
