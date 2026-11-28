"""h3_audio_roundtrip.py — encoder -> decoder composition parity.

Each half is already 1:1 in isolation, which does not prove they compose: the latent that leaves
`encode()` has to be in exactly the layout, scale and orientation `decode()` expects. This feeds
the SAME latent (the C encoder's output, duplicated to both channels) to both decoders and compares
waveforms.

Inputs:
  build/enc/c_enc_latents1.bin   [32, 40] normalised latents from the C encoder (channel 0 of the
                                  seeded 1.0 s clip, seed 1234)
Writes:
  build/rt/latent_dup.bin        {rows=2*frames, cols=32} frame-major, for c_h3_audio_st.exe
  build/rt/wav_ref.f32           reference decode, planar [2][T]
"""
import os
import struct
import sys

import numpy as np
import torch

ROOT = r"C:/Users/eman5/WuBuMM"
OUT = os.path.join(ROOT, "build", "rt")
ENC = os.path.join(ROOT, "build", "enc")
CKPT = r"D:/code/Wan2GP/ckpts/MiniMax-H3-audio_vae_fp32.safetensors"


def load(p):
    with open(p, "rb") as f:
        c, t = struct.unpack("ii", f.read(8))
        return np.frombuffer(f.read(), np.float32).reshape(c, t)


def main():
    os.makedirs(OUT, exist_ok=True)
    sys.path.insert(0, r"D:/code/Wan2GP")
    from safetensors.torch import load_file
    from models.minimax_h3.audio_vae import MiniMaxH3AudioVAE

    m = MiniMaxH3AudioVAE()
    sd = load_file(CKPT)
    m.load_state_dict({k: v for k, v in sd.items() if k not in ("latents_mean", "latents_std")},
                      strict=False)
    m.eval()

    # the C encoder only saw channel 0, so duplicate it: both decoders then receive identical input
    c_lat = load(os.path.join(ENC, "c_enc_latents1.bin"))          # [32, 40]
    lat = np.stack([c_lat, c_lat], axis=0)                          # [2, 32, 40]
    frames = lat.shape[-1]

    # frame-major [2*frames, 32] is what the C decoder harness reads
    with open(os.path.join(OUT, "latent_dup.bin"), "wb") as f:
        f.write(struct.pack("ii", 2 * frames, lat.shape[1]))
        f.write(np.ascontiguousarray(lat.transpose(0, 2, 1)).astype(np.float32).tobytes())

    # WanGP's wrapper boundary is [1, channels, stereo, frames] (it permutes internally), NOT the
    # official [stereo, 1, samples] batch - passing the official layout raises a permute() error.
    z = torch.from_numpy(lat.copy()).float().permute(1, 0, 2).unsqueeze(0)   # [1, 32, 2, T]
    with torch.no_grad():
        wav = m.decode(z)
    w = wav.squeeze().reshape(2, -1).numpy().astype(np.float32)     # planar [2, T']
    with open(os.path.join(OUT, "wav_ref.f32"), "wb") as f:
        f.write(w.tobytes())
    print(f"reference decode: latents [2,32,{frames}] -> wav [2,{w.shape[1]}]  rms {np.sqrt((w**2).mean()):.6f}")


if __name__ == "__main__":
    main()
