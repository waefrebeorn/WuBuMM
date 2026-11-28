"""h3_audio_denorm_impact.py — how much does the missing denormalisation cost?

The C audio decoder fed the NORMALISED latent straight into dec_in_proj (no latents*std+mean).
Wan2GP's MiniMaxH3AudioVAE.decode does the denormalisation inside the model, so this script runs
the model twice - once through decode() (correct) and once through its parent's decode() on the
raw latent (what the C did) - and reports the difference. Same weights, same latent, one variable.

Usage: h3_audio_denorm_impact.py <latent.bin>
"""
import struct
import sys

import numpy as np

sys.path.insert(0, "D:/code/Wan2GP")
CKPT = "D:/code/Wan2GP/ckpts/MiniMax-H3-audio_vae_fp32.safetensors"


def cos(a, b):
    a = a.ravel().astype(np.float64)
    b = b.ravel().astype(np.float64)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def main():
    lat_path = sys.argv[1]
    import torch
    from safetensors.torch import load_file
    from models.minimax_h3.audio_vae import MiniMaxH3AudioVAE

    with open(lat_path, "rb") as fh:
        rows, cols = struct.unpack("ii", fh.read(8))
        z = np.frombuffer(fh.read(), dtype=np.float32).reshape(rows, cols).copy()
    n_ch, frames = 2, rows // 2
    print(f"latent [{rows},{cols}] = {n_ch}ch x {frames} frames, rms {np.sqrt((z**2).mean()):.4f}")

    model = MiniMaxH3AudioVAE()
    sd = load_file(CKPT)
    sd = {k: v for k, v in sd.items() if k not in ("latents_mean", "latents_std")}
    model.load_state_dict(sd, strict=False)
    model.eval()

    zz = z.reshape(n_ch, frames, cols).transpose(2, 0, 1)
    lat = torch.from_numpy(np.ascontiguousarray(zz)).float().unsqueeze(0)   # [1,32,2,T]

    parent = super(MiniMaxH3AudioVAE, model)
    with torch.no_grad():
        correct = model.decode(lat).float().cpu().numpy()          # with latents*std+mean
        raw = parent.decode(lat[0].permute(1, 0, 2), return_dict=False)[0]
        raw = raw.transpose(0, 1).float().cpu().numpy()            # without denorm

    print(f"with denorm : rms {np.sqrt((correct**2).mean()):.4f}  range [{correct.min():.3f}, {correct.max():.3f}]")
    print(f"without     : rms {np.sqrt((raw**2).mean()):.4f}  range [{raw.min():.3f}, {raw.max():.3f}]")
    print(f"cos(with, without) = {cos(correct, raw):.9f}")
    print(f"  same shape? {correct.shape} vs {raw.shape}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
