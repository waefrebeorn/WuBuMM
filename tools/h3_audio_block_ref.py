"""h3_audio_block_ref.py — reference for ONE AMP block, to diff against the C block.

The C audio decoder's h3_amp_block_forward explodes (rms 0.678 in -> 3.3e10 out) with tensors
verified sane, so the defect is inside the block, not the loader. This dumps the model's own
first resblock output for a seeded input so the C implementation can be diffed against it.

Writes:
  <out>.in   int32 {C, T} header + C*T f32   (input, [C][T] row-major)
  <out>.ref  same layout                     (reference block output)

Usage: h3_audio_block_ref.py <out.prefix> [--stage 0 --block 0] [--T 210] [--seed 7]
"""
import argparse
import struct
import sys

import numpy as np

sys.path.insert(0, "D:/code/Wan2GP")
CKPT = "D:/code/Wan2GP/ckpts/MiniMax-H3-audio_vae_fp32.safetensors"


def write_bin(path, a):
    a = np.ascontiguousarray(a, dtype=np.float32)
    with open(path, "wb") as f:
        f.write(struct.pack("ii", a.shape[0], a.shape[1]))
        f.write(a.tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--stage", type=int, default=0)
    ap.add_argument("--block", type=int, default=0)
    ap.add_argument("--T", type=int, default=210)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()

    import torch
    from safetensors.torch import load_file
    from models.minimax_h3.audio_vae import MiniMaxH3AudioVAE

    model = MiniMaxH3AudioVAE()
    sd = load_file(CKPT)
    sd = {k: v for k, v in sd.items() if k not in ("latents_mean", "latents_std")}
    model.load_state_dict(sd, strict=False)
    model.eval()

    rb = a.stage * 3 + a.block
    blk = model.decoder.resblocks[rb]
    print(f"resblock {rb} (stage {a.stage} block {a.block}): {type(blk).__name__}")
    for n, p in blk.named_parameters():
        if "weight_v" in n or "weight_g" in n or "bias" in n:
            print(f"   {n}: {tuple(p.shape)}")
        if n.endswith("act.alpha") or n.endswith("act.beta"):
            print(f"   {n}: {tuple(p.shape)} range [{p.min().item():.4f}, {p.max().item():.4f}]")
            break
    # ParametrizedConv1d exposes the FOLDED weight; v/g live in the parametrization dict.
    C = blk.convs1[0].weight.shape[0]
    for nm, mod in list(blk.named_modules())[:4]:
        if hasattr(mod, "parametrizations"):
            for pname, par in mod.parametrizations.items():
                print(f"   parametrization {nm}.{pname}:",
                      {k: tuple(v.shape) for k, v in par.named_parameters()})
    print(f"channels C={C}, T={a.T}")

    rng = np.random.default_rng(a.seed)
    x = rng.standard_normal((1, C, a.T)).astype(np.float32) * 0.5
    xt = torch.from_numpy(x)
    with torch.no_grad():
        y = blk(xt)
    y = y.cpu().numpy()
    print(f"in  rms {np.sqrt((x**2).mean()):.6f} range [{x.min():.3f}, {x.max():.3f}]")
    print(f"out rms {np.sqrt((y**2).mean()):.6f} range [{y.min():.3f}, {y.max():.3f}]")

    write_bin(a.out + ".in", x[0])
    write_bin(a.out + ".ref", y[0])
    print(f"wrote {a.out}.in / {a.out}.ref  C={C} T={a.T}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
