#!/usr/bin/env python3
"""Generate reference VAE output using Wan2GP's PyTorch implementation."""
import sys
import os

# Must run from Wan2GP directory for imports to work
os.chdir("D:/code/Wan2GP")
sys.path.insert(0, "D:/code/Wan2GP")

import numpy as np
import torch
from safetensors.torch import load_file

# Load the VAE checkpoint
ckpt_path = "D:/code/Wan2GP/ckpts/MiniMax-H3-video_vae_fp16.safetensors"
sd = load_file(ckpt_path)

# Define the decoder inline to avoid importing the full Wan2GP model hierarchy
import math
import torch.nn as nn
import torch.nn.functional as F

class RotaryEmbeddingND(nn.Module):
    def __init__(self, dim, rotary_base=100.0, n_dim=3):
        super().__init__()
        self.n_dim = n_dim
        self.angle_scale = 2.0 * math.pi
        inv_freq = 1 / rotary_base ** torch.arange(0, 1, 2 * n_dim / dim, dtype=torch.float32)
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, img_ids):
        angles = (
            self.angle_scale
            * img_ids[:, :, :, None].float()
            * self.inv_freq.to(img_ids.device)[None, None, None, :]
        )
        angles = angles.flatten(2, 3)
        c, s = torch.cos(angles), torch.sin(angles)
        table = torch.stack([c, -s, s, c], dim=-1).reshape(*angles.shape[:2], 1, angles.shape[-1], 2, 2)
        return table.to(img_ids.dtype)

def create_token_ids(patch_dims, device, dtype):
    coords_list = []
    for dim_size in patch_dims:
        coords = torch.arange(0.5, dim_size, dtype=dtype, device=device)
        coords = coords / dim_size
        coords = 2.0 * coords - 1.0
        coords_list.append(coords)
    coords = torch.stack(torch.meshgrid(*coords_list, indexing="ij"), dim=-1)
    return coords.flatten(0, len(patch_dims) - 1).unsqueeze(0)

def apply_rope_split_half(q, k, rope_emb):
    """Apply rotary embedding using rotation matrices.
    rope_emb: [B, S, 1, pairs, 2, 2]
    q, k: [..., D] where the first rot dims get RoPE
    """
    rot = rope_emb.shape[-3] * 2  # number of dims that get rope
    q_rot = q[..., :rot]
    k_rot = k[..., :rot]
    
    # Save original shape and reshape to [..., pairs, 2]
    q_shape = q_rot.shape
    k_shape = k_rot.shape
    q_pairs = q_rot.reshape(*q_shape[:-1], rot // 2, 2)
    k_pairs = k_rot.reshape(*k_shape[:-1], rot // 2, 2)
    
    # rope_emb: [B, S, 1, pairs, 2, 2]
    # q_pairs: [B, S, (H,), pairs, 2]
    # We need: [..., pairs, 1, 2] @ [B, S, 1, pairs, 2, 2] -> [..., pairs, 1, 2]
    # Insert a dim before pairs for the matmul
    q_pairs = q_pairs.unsqueeze(-2)  # [..., pairs, 1, 2]
    k_pairs = k_pairs.unsqueeze(-2)
    
    # Broadcast matmul: [..., pairs, 1, 2] @ [B, S, 1, pairs, 2, 2]
    # The 1 in rope_emb dim 2 broadcasts to H
    q_rotated = torch.matmul(q_pairs, rope_emb).squeeze(-2)  # [..., pairs, 2]
    k_rotated = torch.matmul(k_pairs, rope_emb).squeeze(-2)
    
    q_out = q.clone()
    k_out = k.clone()
    q_out[..., :rot] = q_rotated.reshape(q_shape)
    k_out[..., :rot] = k_rotated.reshape(k_shape)
    return q_out, k_out

class FeedForward(nn.Module):
    def __init__(self, dim, mult=4, bias=True):
        super().__init__()
        inner_dim = dim * mult
        self.w1 = nn.Linear(dim, inner_dim * 2, bias=bias)
        self.w2 = nn.Linear(inner_dim, dim, bias=bias)

    def forward(self, x):
        gate, x = self.w1(x).chunk(2, dim=-1)
        return self.w2(F.silu(gate).mul_(x))

class Attention(nn.Module):
    def __init__(self, heads, dim_head, bias=True, eps=1e-5):
        super().__init__()
        self.dim_head = dim_head
        self.heads = heads
        inner_dim = dim_head * heads
        self.norm_q = nn.RMSNorm(dim_head, eps=eps, elementwise_affine=False)
        self.norm_k = nn.RMSNorm(dim_head, eps=eps, elementwise_affine=False)
        self.to_qkv = nn.Linear(inner_dim, inner_dim * 3, bias=bias)
        self.to_out = nn.Linear(inner_dim, inner_dim, bias=bias)

    def forward(self, x, rotary_pos_emb=None):
        batch_size, seq_len, _ = x.shape
        qkv = self.to_qkv(x)
        qkv = qkv.view(batch_size, seq_len, -1, 3 * self.dim_head)
        query, key, value = torch.chunk(qkv, 3, dim=-1)

        query = self.norm_q(query.float()).to(query.dtype)
        key = self.norm_k(key.float()).to(key.dtype)

        if rotary_pos_emb is not None:
            rot = rotary_pos_emb.shape[-3] * 2
            query[..., :rot], key[..., :rot] = apply_rope_split_half(
                query[..., :rot], key[..., :rot], rotary_pos_emb)

        # Per-head attention
        query = query.transpose(1, 2)  # [B, H, S, D]
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)
        
        scale = 1.0 / math.sqrt(self.dim_head)
        attn_weights = torch.matmul(query, key.transpose(-2, -1)) * scale
        attn_weights = F.softmax(attn_weights, dim=-1)
        out = torch.matmul(attn_weights, value)  # [B, H, S, D]
        
        out = out.transpose(1, 2).contiguous()  # [B, S, H, D]
        out = out.view(batch_size, seq_len, -1)  # [B, S, H*D]
        return self.to_out(out)

class TransformerBlock(nn.Module):
    def __init__(self, heads, dim_head, bias=True, eps=1e-5):
        super().__init__()
        dim = heads * dim_head
        self.norm1 = nn.RMSNorm(dim, elementwise_affine=True, eps=eps)
        self.attn = Attention(heads=heads, dim_head=dim_head, bias=bias, eps=eps)
        self.scale1 = nn.Parameter(torch.zeros(dim))
        self.norm2 = nn.RMSNorm(dim, elementwise_affine=True, eps=eps)
        self.ff = FeedForward(dim=dim, bias=bias)
        self.scale2 = nn.Parameter(torch.zeros(dim))

    def forward(self, x, rotary_pos_emb=None):
        branch = self.attn(self.norm1(x.to(self.norm1.weight.dtype)).to(x.dtype), rotary_pos_emb)
        x = x.addcmul_(branch, self.scale1.to(x.dtype))
        branch = self.ff(self.norm2(x.to(self.norm2.weight.dtype)).to(x.dtype))
        return x.addcmul_(branch, self.scale2.to(x.dtype))

class MiniMaxH3VideoViTDecoder3d(nn.Module):
    def __init__(self, patch_size=16, patch_size_t=4, in_channels=24, out_channels=3,
                 num_layers=36, heads=32, dim_head=64, rope_theta=100.0,
                 rope_dim_ratio=0.75, bias=True, eps=1e-5, num_register_tokens=4):
        super().__init__()
        dim = heads * dim_head
        self.patch_size = patch_size
        self.patch_size_t = patch_size_t
        self.out_channels = out_channels
        self.num_register_tokens = num_register_tokens

        self.pos_embed = RotaryEmbeddingND(int(dim_head * rope_dim_ratio), rope_theta, n_dim=3)
        self.x_embedder = nn.Linear(in_channels, dim)
        self.register_tokens = nn.Parameter(torch.empty(1, num_register_tokens, dim))
        self.mask_token = nn.Parameter(torch.empty(1, 1, dim))

        self.transformer_blocks = nn.ModuleList(
            [TransformerBlock(heads=heads, dim_head=dim_head, bias=bias, eps=eps)
             for _ in range(num_layers)]
        )

        self.norm_out = nn.LayerNorm(dim, elementwise_affine=True, eps=eps)
        self.proj_out = nn.Linear(dim, out_channels * patch_size_t * patch_size * patch_size)

    def forward(self, x):
        B, C, latent_T, latent_H, latent_W = x.shape
        h = self.x_embedder(x.flatten(2).transpose(1, 2))
        num_patches = h.shape[1]
        num_suffix = 1 + self.num_register_tokens
        h = torch.cat([h, self.register_tokens.expand(B, -1, -1), torch.zeros_like(h[:, 0:1, :])], dim=1)

        img_ids = create_token_ids((latent_T, latent_H, latent_W), x.device, x.dtype).expand(B, -1, -1)
        suffix_ids = torch.zeros((B, num_suffix, 3), device=x.device, dtype=img_ids.dtype)
        img_ids = torch.cat([img_ids, suffix_ids], dim=1)
        rotary_pos_emb = self.pos_embed(img_ids)

        for block in self.transformer_blocks:
            h = block(h, rotary_pos_emb)

        output = self.proj_out(self.norm_out(h))
        output = output[:, :num_patches, :]
        output = output.view(B, latent_T, latent_H, latent_W, self.out_channels, self.patch_size_t, self.patch_size, self.patch_size)
        output = output.permute(0, 4, 1, 5, 2, 6, 3, 7).contiguous()
        output = output.reshape(B, self.out_channels, latent_T * self.patch_size_t, latent_H * self.patch_size, latent_W * self.patch_size)
        return output

# Create the decoder
decoder = MiniMaxH3VideoViTDecoder3d(
    patch_size=16, patch_size_t=4, in_channels=24, out_channels=3,
    num_layers=36, heads=32, dim_head=64, rope_theta=100.0,
    rope_dim_ratio=0.75, bias=True, eps=1e-5, num_register_tokens=4,
)

# Load weights
state_dict = {}
for k, v in sd.items():
    if k.startswith("decoder."):
        new_key = k[len("decoder."):]
        state_dict[new_key] = v

model_keys = set(decoder.state_dict().keys())
loaded_keys = set(state_dict.keys())
missing = model_keys - loaded_keys
extra = loaded_keys - model_keys
if missing:
    print(f"MISSING keys ({len(missing)}): {sorted(missing)[:10]}")
if extra:
    print(f"Extra keys ({len(extra)}): {sorted(extra)[:10]}")

decoder.load_state_dict(state_dict, strict=False)
decoder.eval()
print(f"Decoder loaded: {sum(p.numel() for p in decoder.parameters()):,} params")

# Load input
with open("C:/Users/eman5/WuBuMM/build/h3_vae_input_v2.bin", "rb") as f:
    dims = np.frombuffer(f.read(8), dtype=np.int32)
    inp = np.frombuffer(f.read(), dtype=np.float32).reshape(dims[0], dims[1])
print(f"Input shape: {inp.shape}, range: [{inp.min():.4f}, {inp.max():.4f}]")

# Convert to torch tensor [B, C, T, H, W]
latent_t, latent_h, latent_w = 7, 16, 28
x = torch.from_numpy(inp).reshape(1, latent_t, latent_h, latent_w, 24).permute(0, 4, 1, 2, 3).float()
print(f"Input tensor shape: {x.shape}")

# Run decoder
with torch.no_grad():
    output = decoder(x)

print(f"Output shape: {output.shape}")
out_np = output.numpy()
print(f"Output range: [{out_np.min():.4f}, {out_np.max():.4f}]")

# Convert back to [3136, 3072] format
B, C, T, H, W = out_np.shape
pt, ph, pw = 4, 16, 16
out_cube = out_np.reshape(B, C, latent_t, pt, latent_h, ph, latent_w, pw)
out_perm = out_cube.transpose(0, 2, 4, 6, 1, 3, 5, 7)
out_flat = out_perm.reshape(latent_t * latent_h * latent_w, C * pt * ph * pw)
print(f"Flat output: {out_flat.shape}")

with open("C:/Users/eman5/WuBuMM/build/h3_vae_pytorch_ref.bin", "wb") as f:
    header = np.array([3136, 3072], dtype=np.int32)
    f.write(header.tobytes())
    f.write(out_flat.astype(np.float32).tobytes())

print(f"Saved pytorch reference to build/h3_vae_pytorch_ref.bin")
