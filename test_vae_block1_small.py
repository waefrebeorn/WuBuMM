#!/usr/bin/env python3
"""
test_vae_block1_small.py — Run 1 VAE block with small sequence for fast C comparison.
Uses only 64 latent tokens (4x4x4) instead of 3136.
"""
import sys, os, struct, numpy as np

sys.path.insert(0, r"D:\code\Wan2GP")
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import torch
from safetensors.torch import load_file

def main():
    weights_dir = r"D:\code\Wan2GP\ckpts"
    output_ref = r"C:\Users\eman5\WuBuMM\build\h3_vae_block1_small_ref.npy"
    output_latents = r"C:\Users\eman5\WuBuMM\build\h3_vae_small_input.bin"

    # Load VAE weights
    sd = load_file(os.path.join(weights_dir, "MiniMax-H3-video_vae_fp16.safetensors"), device="cpu")

    def get(key):
        return sd[key].float()

    # Create small latents: [64, 24] (4x4x4)
    num_small = 64
    small_t, small_h, small_w = 4, 4, 4
    latents = np.random.randn(num_small, 24).astype(np.float32) * 0.5

    # Save small latents for C code
    with open(output_latents, 'wb') as f:
        np.array([num_small, 24], dtype=np.int32).tofile(f)
        latents.tofile(f)
    print(f"Saved small latents: {latents.shape}")

    # Process in torch
    latents_mean = get("latents_mean")
    latents_std = get("latents_std")
    z = torch.from_numpy(latents) * latents_std + latents_mean

    pq_w = get("post_quant_conv.weight").squeeze()
    pq_b = get("post_quant_conv.bias")
    z = z @ pq_w.T + pq_b

    x_w = get("decoder.x_embedder.weight")
    x_b = get("decoder.x_embedder.bias")
    x = z @ x_w.T + x_b
    print(f"After x_embed: [{x.min():.4f}, {x.max():.4f}]")

    # Append register_tokens + cls_token
    reg = get("decoder.register_tokens").squeeze(0)  # [4, 2048]
    cls_tok = torch.zeros(1, 2048)
    x = torch.cat([x, reg, cls_tok], dim=0)  # [69, 2048]

    # Compute RoPE for 4x4x4
    t_coords = 2.0 * (torch.arange(0.5, small_t) / small_t) - 1.0
    h_coords = 2.0 * (torch.arange(0.5, small_h) / small_h) - 1.0
    w_coords = 2.0 * (torch.arange(0.5, small_w) / small_w) - 1.0
    grid = torch.stack(torch.meshgrid(t_coords, h_coords, w_coords, indexing='ij'), dim=-1).flatten(0, 2)
    suffix = torch.zeros(5, 3)
    pos_ids = torch.cat([grid, suffix], dim=0)  # [69, 3]

    rope_dim = 48
    inv_freq = 1.0 / 100.0 ** torch.arange(0, 1, 6 / rope_dim)
    angles = 2 * torch.pi * pos_ids.unsqueeze(-1) * inv_freq[None, None, :]
    angles = angles.flatten(1, 2).repeat(1, 2)
    cos = angles.cos().unsqueeze(1)  # [69, 1, 48]
    sin = angles.sin().unsqueeze(1)

    # Block 0
    block_idx = 0
    norm1_w = get(f"decoder.transformer_blocks.{block_idx}.norm1.weight")
    qkv_w = get(f"decoder.transformer_blocks.{block_idx}.attn.to_qkv.weight")
    qkv_b = get(f"decoder.transformer_blocks.{block_idx}.attn.to_qkv.bias")
    out_w = get(f"decoder.transformer_blocks.{block_idx}.attn.to_out.weight")
    out_b = get(f"decoder.transformer_blocks.{block_idx}.attn.to_out.bias")
    norm2_w = get(f"decoder.transformer_blocks.{block_idx}.norm2.weight")
    w1_w = get(f"decoder.transformer_blocks.{block_idx}.ff.w1.weight")
    w1_b = get(f"decoder.transformer_blocks.{block_idx}.ff.w1.bias")
    w2_w = get(f"decoder.transformer_blocks.{block_idx}.ff.w2.weight")
    w2_b = get(f"decoder.transformer_blocks.{block_idx}.ff.w2.bias")
    scale1 = get(f"decoder.transformer_blocks.{block_idx}.scale1")
    scale2 = get(f"decoder.transformer_blocks.{block_idx}.scale2")

    H, D = 32, 64

    def rmsnorm(x, w):
        ss = (x * x).mean(-1, keepdim=True)
        return x / torch.sqrt(ss + 1e-6) * w

    n1 = rmsnorm(x, norm1_w)
    qkv = n1 @ qkv_w.T + qkv_b
    qkv = qkv.reshape(69, H, 3, D)
    q = qkv[:, :, 0, :].unsqueeze(0)  # [1, 69, H, D]
    k = qkv[:, :, 1, :].unsqueeze(0)
    v = qkv[:, :, 2, :].unsqueeze(0)

    # RoPE
    cos_exp = cos.unsqueeze(0).expand(1, -1, H, -1)
    sin_exp = sin.unsqueeze(0).expand(1, -1, H, -1)

    def apply_rope(t, c, s):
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

    q = apply_rope(q, cos_exp, sin_exp)
    k = apply_rope(k, cos_exp, sin_exp)

    # QK norm
    def qk_norm(t):
        ss = (t * t).mean(-1, keepdim=True)
        return t / torch.sqrt(ss + 1e-6)

    q = qk_norm(q)
    k = qk_norm(k)

    # Attention
    scores = torch.matmul(q, k.transpose(-2, -1)) / (D ** 0.5)
    scores = scores.transpose(1, 2)  # [1, H, 69, 69]
    attn = torch.softmax(scores, dim=-1)
    out = torch.matmul(attn, v.transpose(1, 2))  # [1, H, 69, D]
    out = out.transpose(1, 2).reshape(1, 69, H * D)
    out = out @ out_w.T + out_b

    x = x.unsqueeze(0) + out * scale1

    # RMSNorm 2
    n2 = rmsnorm(x, norm2_w)

    # FFN: SwiGLU with SiLU
    f1 = n2 @ w1_w.T + w1_b
    gate = f1[..., :8192]
    up = f1[..., 8192:]
    f2 = torch.nn.functional.silu(gate) * up
    f2 = f2 @ w2_w.T + w2_b
    x = x + f2 * scale2

    x = x.squeeze(0)[:num_small]  # [64, 2048]
    print(f"After block 0: [{x.min():.4f}, {x.max():.4f}]")

    np.save(output_ref, x.numpy().astype(np.float32))
    print(f"Saved to {output_ref}")

if __name__ == "__main__":
    main()
