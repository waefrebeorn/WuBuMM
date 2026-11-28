"""h3_enc_pre_stages.py — dump pre_block sub-stages so the C side can be diffed stage by stage.

The whole-block cosine (0.999999684) is not good enough to call done, and isolating showed the
error is introduced inside pre_block rather than inherited from the trunk. So expose the
internals: norm1 output, qkv, post-attention (head-mean, pre-pool), pooled, attn.proj out,
shortcut, residual, and the final y.

Writes build/enc/ref_pre_<stage>.bin with the {int32 C, int32 T, float32} header used everywhere
else in this harness.
"""
import os
import struct
import sys

import numpy as np
import torch

ROOT = r"C:/Users/eman5/WuBuMM"
OUT = os.path.join(ROOT, "build", "enc")


def load(path):
    with open(path, "rb") as fh:
        c, t = struct.unpack("ii", fh.read(8))
        return np.frombuffer(fh.read(), np.float32).reshape(c, t)


def dump(tag, arr):
    a = np.ascontiguousarray(arr.astype(np.float32))
    if a.ndim == 1:
        a = a[None, :]
    c, t = a.shape
    with open(os.path.join(OUT, f"ref_pre_{tag}.bin"), "wb") as fh:
        fh.write(struct.pack("ii", c, t))
        fh.write(a.tobytes())
    print(f"  ref_pre_{tag:<10} [{c:4d},{t:4d}] rms {np.sqrt((a**2).mean()):.6f}")


def main():
    sys.path.insert(0, r"D:/code/Wan2GP")
    from safetensors.torch import load_file
    from models.minimax_h3.audio_vae import MiniMaxH3AudioVAE

    m = MiniMaxH3AudioVAE()
    sd = load_file(r"D:/code/Wan2GP/ckpts/MiniMax-H3-audio_vae_fp32.safetensors")
    sd = {k: v for k, v in sd.items() if k not in ("latents_mean", "latents_std")}
    m.load_state_dict(sd, strict=False)
    m.eval()

    blk7 = load(os.path.join(OUT, "ref_enc_blk7.bin"))          # [2048, 40]
    x = torch.from_numpy(blk7).unsqueeze(0).transpose(1, 2)     # [1, 40, 2048]
    pb = m.pre_block

    with torch.no_grad():
        n1 = pb.norm1(x)
        dump("norm1", n1[0].transpose(0, 1).numpy())

        qkv = torch.nn.functional.linear(n1, pb.attn.qkv.weight,
                                         torch.cat((pb.attn.q_bias, pb.attn.zero_k_bias, pb.attn.v_bias)))
        dump("qkv", qkv[0].transpose(0, 1).numpy())              # [6144, T]

        attn = pb.attn
        b, t, _ = n1.shape
        q, k, v = qkv.reshape(b, t, 3, attn.num_heads, attn.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
        # reference processor path: sdpa with causal=True, then heads are MEAN-pooled
        import torch.nn.functional as F
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        hm = torch.mean(o, dim=1)                                # [1, T, head_dim]
        dump("attnmean", hm[0].transpose(0, 1).numpy())
        pooled = F.adaptive_avg_pool1d(hm, attn.out_dim)
        dump("pooled", pooled[0].transpose(0, 1).numpy())
        a_out = attn.proj(pooled)
        dump("attnproj", a_out[0].transpose(0, 1).numpy())

        shortcut = pb.proj(pb.norm3(x))
        dump("shortcut", shortcut[0].transpose(0, 1).numpy())
        res = shortcut + a_out
        dump("res", res[0].transpose(0, 1).numpy())
        y = res + pb.mlp(pb.norm2(res))
        dump("y", y[0].transpose(0, 1).numpy())


if __name__ == "__main__":
    main()
