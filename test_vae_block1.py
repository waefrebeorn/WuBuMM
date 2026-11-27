#!/usr/bin/env python3
"""
test_vae_block1.py — Run 1 VAE decoder block in Python (Wan2GP weights) and save output.
"""
import sys, os, struct, numpy as np

sys.path.insert(0, r"D:\code\Wan2GP")
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import torch
from safetensors.torch import load_file

def main():
    weights_dir = r"D:\code\Wan2GP\ckpts"
    latents_file = r"C:\Users\eman5\WuBuMM\build\h3_vae_input.bin"
    output_file = r"C:\Users\eman5\WuBuMM\build\h3_vae_block1_ref.bin"

    # Load latents
    with open(latents_file, 'rb') as f:
        dims = struct.unpack('ii', f.read(8))
        latents = np.frombuffer(f.read(), dtype=np.float32).reshape(dims[0], dims[1])
    print(f"Latents: {latents.shape}, range=[{latents.min():.4f}, {latents.max():.4f}]")

    # Load VAE weights
    sd = load_file(os.path.join(weights_dir, "MiniMax-H3-video_vae_fp16.safetensors"), device="cpu")

    # Convert to torch
    def get(key):
        t = sd[key].float()
        return t

    # Latent normalization
    latents_mean = get("latents_mean")  # [24]
    latents_std = get("latents_std")    # [24]
    z = latents * latents_std.numpy() + latents_mean.numpy()
    z = torch.from_numpy(z).float()  # [3136, 24]
    print(f"After norm: [{z.min():.4f}, {z.max():.4f}]")

    # post_quant_conv
    pq_w = get("post_quant_conv.weight").squeeze()  # [24, 24]
    pq_b = get("post_quant_conv.bias")  # [24]
    z = z @ pq_w.T + pq_b  # [3136, 24]
    print(f"After pq: [{z.min():.4f}, {z.max():.4f}]")

    # x_embedder
    x_w = get("decoder.x_embedder.weight")  # [2048, 24]
    x_b = get("decoder.x_embedder.bias")    # [2048]
    x = z @ x_w.T + x_b  # [3136, 2048]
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

    # RoPE
    rope_dim = 48
    theta = 100.0
    inv_freq = 1.0 / theta ** torch.arange(0, 1, 6 / rope_dim)  # [8]
    angles = 2 * torch.pi * pos_ids.unsqueeze(-1) * inv_freq[None, None, :]  # [3141, 3, 8]
    angles = angles.flatten(1, 2)  # [3141, 24]
    angles = angles.repeat(1, 2)   # [3141, 48]
    cos = angles.cos().unsqueeze(1)  # [3141, 1, 48]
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

    # RMSNorm 1
    def rmsnorm(x, w):
        ss = (x * x).mean(-1, keepdim=True)
        return x / torch.sqrt(ss + 1e-6) * w

    n1 = rmsnorm(x, norm1_w)

    # QKV
    qkv = n1 @ qkv_w.T + qkv_b  # [3141, 3*2048]
    qkv = qkv.reshape(3141, H, 3, D)
    q = qkv[:, :, 0, :]  # [3141, H, D]
    k = qkv[:, :, 1, :]
    v = qkv[:, :, 2, :]

    # RoPE on Q, K
    def apply_rope(t, cos_sin):
        c, s = cos_sin
        c = c.expand_as(t)
        s = s.expand_as(t)
        rot_dim = c.shape[-1]
        t_rot = t[..., :rot_dim]
        t_pass = t[..., rot_dim:]
        half = rot_dim // 2
        t_first = t_rot[..., :half]
        t_second = t_rot[..., half:]
        t_rot_out = torch.cat([
            t_first * c[..., :half] - t_second * s[..., :half],
            t_second * c[..., half:] + t_first * s[..., half:]
        ], dim=-1)
        return torch.cat([t_rot_out, t_pass], dim=-1)

    q = q.unsqueeze(0)  # [1, 3141, H, D]
    k = k.unsqueeze(0)
    v = v.unsqueeze(0)

    # Apply RoPE (cos/sin shape: [3141, 1, 48])
    cos_expanded = cos.unsqueeze(0).expand(1, -1, H, -1)  # [1, 3141, H, 48]
    sin_expanded = sin.unsqueeze(0).expand(1, -1, H, -1)

    def apply_rope_4d(t, c, s):
        rot_dim = c.shape[-1]  # 48
        t_rot = t[..., :rot_dim]
        t_pass = t[..., rot_dim:]
        half = rot_dim // 2  # 24
        t_first = t_rot[..., :half]
        t_second = t_rot[..., half:]
        t_rot_out = torch.cat([
            t_first * c[..., :half] - t_second * s[..., :half],
            t_second * c[..., half:] + t_first * s[..., half:]
        ], dim=-1)
        return torch.cat([t_rot_out, t_pass], dim=-1)

    q = apply_rope_4d(q, cos_expanded, sin_expanded)
    k = apply_rope_4d(k, cos_expanded, sin_expanded)

    # QK norm (per-head, no weight)
    def qk_norm(t):
        ss = (t * t).mean(-1, keepdim=True)
        return t / torch.sqrt(ss + 1e-6)

    q = qk_norm(q)
    k = qk_norm(k)

    # Attention: q,k,v shape [1, 3141, H, D]
    q_t = q.permute(0, 2, 1, 3)  # [1, H, 3141, D]
    k_t = k.permute(0, 2, 1, 3)  # [1, H, 3141, D]
    v_t = v.permute(0, 2, 1, 3)  # [1, H, 3141, D]
    scores = torch.matmul(q_t, k_t.transpose(-2, -1)) / (D ** 0.5)  # [1, H, 3141, 3141]
    attn = torch.softmax(scores, dim=-1)
    out = torch.matmul(attn, v_t)  # [1, H, 3141, D]
    out = out.permute(0, 2, 1, 3)  # [1, 3141, H, D]
    out = out.reshape(1, 3141, H * D)

    # Output proj
    out = out @ out_w.T + out_b
    x = x.unsqueeze(0) + out * scale1

    # RMSNorm 2
    n2 = rmsnorm(x, norm2_w)

    # FFN: SwiGLU with SiLU
    f1 = n2 @ w1_w.T + w1_b  # [1, 3141, 16384]
    gate = f1[..., :8192]
    up = f1[..., 8192:]
    f2 = torch.nn.functional.silu(gate) * up
    f2 = f2 @ w2_w.T + w2_b
    x = x + f2 * scale2

    x = x.squeeze(0)  # [3141, 2048]
    print(f"After block 0: [{x.min():.4f}, {x.max():.4f}]")

    # Save output (just the latent tokens, without register+cls)
    out_np = x[:3136].numpy().astype(np.float32)
    with open(output_file, 'wb') as f:
        np.save(f, out_np)
    print(f"Saved to {output_file}")

if __name__ == "__main__":
    main()
