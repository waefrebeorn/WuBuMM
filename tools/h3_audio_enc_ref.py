"""h3_audio_enc_ref.py — dump the MiniMax-H3 audio VAE **encoder** stage by stage.

The decoder is verified 1:1 in C11. The encoder is the other half: a DAC conv trunk
(64 -> 2048 over strides 2/4/4/5/5, hop 800), then `pre_block` (LayerNorm -> causal attention
whose heads are MEAN-pooled then adaptive-pooled 256->32 -> LayerNorm/GeGLU MLP), then
`mean_proj`. MiniMax-H3 only ever consumes the posterior *mode*, which equals the mean, so the
encoder is deterministic and can be matched to float32 noise.

Writes one file per stage into build/ with a `int32 C, int32 T, float32[C*T]` header, the same
layout the decoder harness already uses, so the C side can diff directly.

CPU-only on purpose (runs while the boss streams): torch.device("cpu").

  python tools/h3_audio_enc_ref.py <ckpt.safetensors> <outdir> [--seconds 1.0] [--seed 1234]
"""
import argparse
import math
import os
import struct

import numpy as np
import torch

# The encoder must stay fp32: the checkpoint is fp32 and the DAC/BigVGAN stack degrades in bf16.
torch.set_grad_enabled(False)


def dump(path, arr, tag):
    a = np.ascontiguousarray(arr.astype(np.float32))
    if a.ndim == 1:
        a = a[None, :]
    c, t = a.shape
    with open(os.path.join(path, f"ref_enc_{tag}.bin"), "wb") as fh:
        fh.write(struct.pack("ii", c, t))
        fh.write(a.tobytes())
    print(f"  ref_enc_{tag:<10} [{c:5d},{t:6d}]  rms {np.sqrt((a**2).mean()):.6f}"
          f"  min {a.min():+.4f} max {a.max():+.4f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpt")
    ap.add_argument("outdir")
    ap.add_argument("--seconds", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=1234)
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)

    import sys
    sys.path.insert(0, r"D:/code/Wan2GP")
    from safetensors.torch import load_file
    from models.minimax_h3.audio_vae import MiniMaxH3AudioVAE

    m = MiniMaxH3AudioVAE()
    sd = load_file(a.ckpt)
    sd = {k: v for k, v in sd.items() if k not in ("latents_mean", "latents_std")}
    missing, unexpected = m.load_state_dict(sd, strict=False)
    if missing:
        print(f"  ! {len(missing)} missing keys, first: {missing[:2]}")
    m.eval()
    enc = m.encoder
    print(f"encoder: dim={m.config.encoder_dim} rates={tuple(m.config.encoder_rates)} "
          f"latent_dim={m.config.latent_dim} ch={m.config.latent_channels} "
          f"hop={math.prod(m.config.encoder_rates)}")

    # deterministic synthetic stereo clip
    n = int(round(a.seconds * m.config.sampling_rate))
    g = torch.Generator().manual_seed(a.seed)
    wave = torch.randn(1, 2, n, generator=g) * 0.5
    wave = wave.clamp(-1, 1)

    # mirror MiniMaxH3AudioVAE.encode: stereo -> batch of 2 mono
    x = wave[0].unsqueeze(1)                       # [2, 1, n]
    hop = math.prod(m.config.encoder_rates)
    right_pad = math.ceil(x.shape[-1] / hop) * hop - x.shape[-1]
    if right_pad:
        x = torch.nn.functional.pad(x, (0, right_pad))

    print(f"input: {tuple(x.shape)}  ({right_pad} samples right-padded to hop {hop})")
    dump(a.outdir, x[0, 0].numpy(), "input")

    # walk the encoder block list so every stage is captureable
    h = x
    for i, layer in enumerate(enc.block):
        h = layer(h)
        tag = f"blk{i}"
        dump(a.outdir, h[0].numpy(), tag)
    enc_out = h
    print(f"encoder out: {tuple(enc_out.shape)}  (expect [2, {m.config.latent_dim}, {n//hop}])")

    # pre_block: [B, C, T] -> [B, T, C]
    pb = m.pre_block(enc_out.transpose(1, 2))
    dump(a.outdir, pb[0].transpose(0, 1).numpy(), "preblock")

    # the reference transposes back to channel-major before the head projections:
    # mean_proj/logs_proj are Conv1d(latent_channels, latent_channels, 1), not Linear
    head_in = pb.transpose(1, 2)                     # [2, 32, 40]
    mean = m.mean_proj(head_in)
    logs = m.logs_proj(head_in)
    dump(a.outdir, mean[0].numpy(), "mean")
    dump(a.outdir, logs[0].numpy(), "logs")

    # final: mode() (== mean), then the per-channel normalisation the pipeline applies
    latents = mean
    mu = m._latents_mean.view(1, -1, 1)
    st = m._latents_std.view(1, -1, 1)
    norm = ((latents - mu) / st).permute(1, 0, 2).unsqueeze(0)   # [1, 32, 2, T]
    flat = norm[0].reshape(-1, norm.shape[-1])                   # [32*2, T], row = c*2 + stereo
    dump(a.outdir, flat.numpy(), "latents")
    print(f"latents out: {tuple(norm.shape)}  -> dumped flat {tuple(flat.shape)}")


if __name__ == "__main__":
    main()
