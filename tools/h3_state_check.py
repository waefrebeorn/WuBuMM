"""h3_state_check.py — did the reference module actually load the checkpoint, or keep random init?

The GeGLU stage disagreed with the C port even though the C matches the formula computed straight
from the checkpoint tensors. The first suspect is not the formula but the model: `load_state_dict`
with strict=False silently keeps randomly initialised weights for any key that does not line up,
and then every "reference" number is measured against a random MLP. Verify identity explicitly.
"""
import sys

import numpy as np
import torch

CKPT = r"D:/code/Wan2GP/ckpts/MiniMax-H3-audio_vae_fp32.safetensors"


def main():
    sys.path.insert(0, r"D:/code/Wan2GP")
    from safetensors.torch import load_file
    from models.minimax_h3.audio_vae import MiniMaxH3AudioVAE

    sd = load_file(CKPT)
    sd = {k: v for k, v in sd.items() if k not in ("latents_mean", "latents_std")}

    m = MiniMaxH3AudioVAE()
    missing, unexpected = m.load_state_dict(sd, strict=False)
    print(f"missing   : {len(missing)}")
    for k in missing[:8]:
        print("   MISSING", k)
    print(f"unexpected: {len(unexpected)}")
    for k in unexpected[:8]:
        print("   UNEXPECTED", k)

    m.eval()
    for name in ("pre_block.mlp.w0.weight", "pre_block.mlp.w1.weight",
                 "pre_block.mlp.w2.weight", "pre_block.mlp.norm.weight",
                 "pre_block.attn.qkv.weight", "mean_proj.weight"):
        mine = dict(m.named_parameters())[name].detach()
        theirs = sd[name]
        same = torch.equal(mine, theirs)
        print(f"  {name:34s} identical={same}"
              f"  max|d| {float((mine - theirs).abs().max()):.3e}"
              f"  model{tuple(mine.shape)} ckpt{tuple(theirs.shape)}")


if __name__ == "__main__":
    main()
