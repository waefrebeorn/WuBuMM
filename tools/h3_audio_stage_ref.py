"""h3_audio_stage_ref.py — per-stage reference dumps of the H3 audio decoder.

Mirrors MiniMaxH3AudioBigVGANDecoder.forward exactly, dumping after:
  dec_in_proj (if present), conv_pre, stage 0 (upsample -> 3 blocks -> mean)
so the C decoder can be diffed stage by stage instead of only end to end.

Usage: h3_audio_stage_ref.py <latent.bin> [--ch 0]
"""
import struct
import sys

import numpy as np

sys.path.insert(0, "D:/code/Wan2GP")
CKPT = "D:/code/Wan2GP/ckpts/MiniMax-H3-audio_vae_fp32.safetensors"


def dump(path, t):
    a = t.detach().cpu().numpy()
    if a.ndim == 3:
        a = a[0]
    a = np.ascontiguousarray(a, dtype=np.float32)
    with open(path, "wb") as f:
        f.write(struct.pack("ii", a.shape[0], a.shape[1]))
        f.write(a.tobytes())
    print(f"  wrote {path} {a.shape}  rms {np.sqrt((a**2).mean()):.6f}")


def main():
    lat = sys.argv[1]
    ch = int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[2] == "--ch" else 0

    with open(lat, "rb") as f:
        rows, cols = struct.unpack("ii", f.read(8))
        z = np.frombuffer(f.read(), dtype=np.float32).reshape(rows, cols).copy()

    import torch
    from safetensors.torch import load_file
    from models.minimax_h3.audio_vae import MiniMaxH3AudioVAE

    m = MiniMaxH3AudioVAE()
    sd = load_file(CKPT)
    sd = {k: v for k, v in sd.items() if k not in ("latents_mean", "latents_std")}
    m.load_state_dict(sd, strict=False)
    m.eval()

    # channel-major [2, frames, 32] -> this channel's [1, 32, frames]
    n_ch, frames = 2, rows // 2
    zz = z.reshape(n_ch, frames, cols)[ch].T[None].copy()      # [1, 32, T]
    zt = torch.from_numpy(zz).float()

    # latents_mean/std come from the config as plain lists
    mean = torch.tensor(list(m.config.latents_mean), dtype=torch.float32).view(1, -1, 1)
    std = torch.tensor(list(m.config.latents_std), dtype=torch.float32).view(1, -1, 1)
    zt = zt * std + mean

    dec = m.decoder
    print(f"latent ch{ch} [1,{cols},{frames}] -> denormalised")
    with torch.no_grad():
        # Reference chain: latents -> dec_in_proj (32 -> 2048, k=1) -> decoder
        zt = m.dec_in_proj(zt)
        dump("build/ref_decinproj.bin", zt)
        h = dec.conv_pre(zt)
        dump("build/ref_convpre.bin", h)
        i = 0
        h = dec.ups[i][0](h)
        dump("build/ref_up0.bin", h)
        residual = None
        for j in range(dec.num_kernels):
            blk = dec.resblocks[i * dec.num_kernels + j](h)
            residual = blk if residual is None else residual + blk
        h = residual / dec.num_kernels
        dump("build/ref_stage0.bin", h)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
