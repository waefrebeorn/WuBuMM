"""h3_ref_audiovae.py — reference audio decode for MiniMax-H3 (Wan2GP's own VAE, CPU/GPU).

Why this exists: tools/audio_vae_decode.py cannot run on the shipped checkpoint - it does
    meta = json.loads(f.metadata()["minimax_h3_audio_vae"])
but that file has NO __metadata__ at all (the header contains only tensors), so it dies on the
first line of setup. Wan2GP's models/minimax_h3/audio_vae.py carries the constants itself
(LATENTS_MEAN / LATENTS_STD) and applies them inside decode(), which makes it the usable
reference:

    waveform = super().decode(latents * std + mean)

The C decoder (src/wubumm_h3_audio_dec.c) had the same omission as the video VAE - no
denormalisation - so this script is also the gate for that fix.

Latent layout on disk (engine dump): int32 header {rows, cols} then rows*cols f32,
channel-major: 2 audio channels x (rows/2) frames x 32 latent channels.

Usage: h3_ref_audiovae.py <latent.bin> <out.f32> [--ckpt path]
"""
import argparse
import struct
import sys

import numpy as np

sys.path.insert(0, "D:/code/Wan2GP")
CKPT = "D:/code/Wan2GP/ckpts/MiniMax-H3-audio_vae_fp32.safetensors"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("latent")
    ap.add_argument("out")
    ap.add_argument("--ckpt", default=CKPT)
    a = ap.parse_args()

    import torch
    from safetensors.torch import load_file
    from models.minimax_h3.audio_vae import MiniMaxH3AudioVAE

    with open(a.latent, "rb") as fh:
        rows, cols = struct.unpack("ii", fh.read(8))
        z = np.frombuffer(fh.read(), dtype=np.float32).reshape(rows, cols)
    n_ch = 2
    frames = rows // n_ch
    print(f"latent [{rows}, {cols}] = {n_ch} ch x {frames} frames, "
          f"rms {np.sqrt((z ** 2).mean()):.4f} range [{z.min():.3f}, {z.max():.3f}]")

    model = MiniMaxH3AudioVAE()
    sd = load_file(a.ckpt)
    sd = {k: v for k, v in sd.items() if k not in ("latents_mean", "latents_std")}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    missing = [k for k in missing if not k.startswith("encoder.")]
    print(f"loaded {len(sd)} tensors, missing(non-encoder) {len(missing)}, unexpected {len(unexpected)}")
    if missing:
        print("  first missing:", missing[:5])
    model.eval()

    # [2ch, frames, 32] -> [32, 2ch, frames] == [ch, stereo, frames] expected by decode()
    zz = z.reshape(n_ch, frames, cols).transpose(2, 0, 1)
    lat = torch.from_numpy(np.ascontiguousarray(zz)).float().unsqueeze(0)   # [1, 32, 2, T]
    print("input to model.decode:", tuple(lat.shape))

    with torch.no_grad():
        w = model.decode(lat)
    w = w.float().cpu().numpy()
    print(f"waveform {w.shape}  rms {np.sqrt((w ** 2).mean()):.4f} "
          f"range [{w.min():.4f}, {w.max():.4f}]")

    w.astype(np.float32).tofile(a.out)
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
