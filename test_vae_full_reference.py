#!/usr/bin/env python3
"""
test_vae_full_reference.py — Run full 36-block VAE in Python (Wan2GP) and save output.
"""
import sys, os, numpy as np

sys.path.insert(0, r"D:\code\Wan2GP")
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import torch
from safetensors.torch import load_file

def main():
    weights_dir = r"D:\code\Wan2GP\ckpts"
    latents_file = r"C:\Users\eman5\WuBuMM\build\h3_vae_input.bin"
    output_file = r"C:\Users\eman5\WuBuMM\build\h3_vae_output_ref.npy"

    # Load latents
    import struct
    with open(latents_file, 'rb') as f:
        dims = struct.unpack('ii', f.read(8))
        latents = np.frombuffer(f.read(), dtype=np.float32).reshape(dims[0], dims[1])
    print(f"Latents: {latents.shape}")

    # Load VAE weights
    sd = load_file(os.path.join(weights_dir, "MiniMax-H3-video_vae_fp16.safetensors"), device="cpu")

    def get(key):
        return sd[key].float()

    # Latent normalization
    latents_mean = get("latents_mean")
    latents_std = get("latents_std")
    z = torch.from_numpy(latents) * latents_std + latents_mean

    # post_quant_conv
    pq_w = get("post_quant_conv.weight").squeeze()  # [24, 24]
    pq_b = get("post_quant_conv.bias")
    z = z @ pq_w.T + pq_b
    print(f"After pq: [{z.min():.4f}, {z.max():.4f}]")

    # x_embedder
    x_w = get("decoder.x_embedder.weight")
    x_b = get("decoder.x_embedder.bias")
    x = z @ x_w.T + x_b
    print(f"After x_embed: [{x.min():.4f}, {x.max():.4f}]")

    # Append register_tokens + cls_token
    reg = get("decoder.register_tokens").squeeze(0)  # [4, 2048]
    cls_tok = torch.zeros(1, 2048)
    x = torch.cat([x, reg, cls_tok], dim=0)  # [3141, 2048]
    print(f"After append: {x.shape}")

    # Compute RoPE
    latent_t, latent_h, latent_w = 7, 16, 28
    t_coords = 2.0 * (torch.arange(0.5, latent_t) / latent_t) - 1.0
    h_coords = 2.0 * (torch.arange(0.5, latent_h) / latent_h) - 1.0
    w_coords = 2.0 * (torch.arange(0.5, latent_w) / latent_w) - 1.0
    grid = torch.stack(torch.meshgrid(t_coords, h_coords, w_coords, indexing='ij'), dim=-1).flatten(0, 2)
    suffix = torch.zeros(5, 3)
    pos_ids = torch.cat([grid, suffix], dim=0)  # [3141, 3]

    rope_dim = 48
    inv_freq = 1.0 / 100.0 ** torch.arange(0, 1, 6 / rope_dim)
    angles = 2 * torch.pi * pos_ids.unsqueeze(-1) * inv_freq[None, None, :]
    angles = angles.flatten(1, 2).repeat(1, 2)
    cos = angles.cos().unsqueeze(1)  # [3141, 1, 48]
    sin = angles.sin().unsqueeze(1)

    H, D = 32, 64

    def rmsnorm(x, w):
        ss = (x * x).mean(-1, keepdim=True)
        return x / torch.sqrt(ss + 1e-6) * w

    def qk_norm_fn(x):
        ss = (x * x).mean(-1, keepdim=True)
        return x / torch.sqrt(ss + 1e-6)

    def apply_rope_4d(t, c, s):
        rot_dim = 48
        t_rot = t[..., :rot_dim]
        t_pass = t[..., rot_dim:]
        half = 24
        t_first = t_rot[..., :half]
        t_second = t_rot[..., half:]
        t_rot_out = torch.cat([
            t_first * c[..., :half] - t_second * s[..., :half],
            t_second * c[..., half:] + t_first * s[..., half:]
        ], dim=-1)
        return torch.cat([t_rot_out, t_pass], dim=-1)

    # Run all 36 blocks
    for blk in range(36):
        norm1_w = get(f"decoder.transformer_blocks.{blk}.norm1.weight")
        qkv_w = get(f"decoder.transformer_blocks.{blk}.attn.to_qkv.weight")
        qkv_b = get(f"decoder.transformer_blocks.{blk}.attn.to_qkv.bias")
        out_w = get(f"decoder.transformer_blocks.{blk}.attn.to_out.weight")
        out_b = get(f"decoder.transformer_blocks.{blk}.attn.to_out.bias")
        norm2_w = get(f"decoder.transformer_blocks.{blk}.norm2.weight")
        w1_w = get(f"decoder.transformer_blocks.{blk}.ff.w1.weight")
        w1_b = get(f"decoder.transformer_blocks.{blk}.ff.w1.bias")
        w2_w = get(f"decoder.transformer_blocks.{blk}.ff.w2.weight")
        w2_b = get(f"decoder.transformer_blocks.{blk}.ff.w2.bias")
        scale1 = get(f"decoder.transformer_blocks.{blk}.scale1")
        scale2 = get(f"decoder.transformer_blocks.{blk}.scale2")

        n1 = rmsnorm(x, norm1_w)
        qkv = n1 @ qkv_w.T + qkv_b
        qkv = qkv.reshape(3141, H, 3, D)
        q = qkv[:, :, 0, :].unsqueeze(0)
        k = qkv[:, :, 1, :].unsqueeze(0)
        v = qkv[:, :, 2, :].unsqueeze(0)

        cos_exp = cos.unsqueeze(0).expand(1, -1, H, -1)
        sin_exp = sin.unsqueeze(0).expand(1, -1, H, -1)
        q = apply_rope_4d(q, cos_exp, sin_exp)
        k = apply_rope_4d(k, cos_exp, sin_exp)

        q = qk_norm_fn(q)
        k = qk_norm_fn(k)

        q_t = q.permute(0, 2, 1, 3)
        k_t = k.permute(0, 2, 1, 3)
        v_t = v.permute(0, 2, 1, 3)
        scores = torch.matmul(q_t, k_t.transpose(-2, -1)) / (D ** 0.5)
        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v_t)
        out = out.permute(0, 2, 1, 3).reshape(1, 3141, H * D)
        out = out @ out_w.T + out_b
        x = x.unsqueeze(0) + out * scale1

        n2 = rmsnorm(x, norm2_w)
        f1 = n2 @ w1_w.T + w1_b
        gate = f1[..., :8192]
        up = f1[..., 8192:]
        f2 = torch.nn.functional.silu(gate) * up
        f2 = f2 @ w2_w.T + w2_b
        x = x + f2 * scale2
        x = x.squeeze(0)

        if (blk + 1) % 6 == 0:
            print(f"  Block {blk+1}/36: [{x.min():.4f}, {x.max():.4f}]")

    # norm_out + proj_out
    norm_out_w = get("decoder.norm_out.weight")
    norm_out_b = get("decoder.norm_out.bias")
    proj_out_w = get("decoder.proj_out.weight")
    proj_out_b = get("decoder.proj_out.bias")

    x = rmsnorm(x, norm_out_w) + norm_out_b
    x = x @ proj_out_w.T + proj_out_b
    x = x[:3136]  # strip register+cls

    print(f"Final output: [{x.min():.4f}, {x.max():.4f}], shape={x.shape}")
    np.save(output_file, x.numpy().astype(np.float32))
    print(f"Saved to {output_file}")

if __name__ == "__main__":
    main()
