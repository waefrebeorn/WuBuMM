#!/usr/bin/env python3
"""Minimal PyTorch DiT reference for verification - fixed shapes."""
import sys, os
import numpy as np
import torch
from safetensors.torch import load_file

print("Loading safetensors...")
sd = load_file("D:/code/Wan2GP/ckpts/MiniMax-H3-Turbo-MERGED.safetensors")

H = 5376
IH = 7168
FD = 14336
HEADS = 56
HDIM = 128
NUM_PATCHES = 784
VIDEO_CH = 96

# Use C code's random input for exact comparison
print("Loading C latent...")
c_latent = np.fromfile("C:/Users/eman5/WuBuMM/build/c_latent.bin", dtype=np.float32)
print(f"C latent: {c_latent.shape}, range=[{c_latent.min():.4f}, {c_latent.max():.4f}]")

# Patchify exactly like C code
patches = np.zeros((NUM_PATCHES, VIDEO_CH), dtype=np.float32)
pidx = 0
for t in range(7):
    for h in range(0, 16, 2):
        for w in range(0, 28, 2):
            idx = 0
            for c in range(24):
                for dh in range(2):
                    for dw in range(2):
                        patches[pidx, idx] = c_latent[(c * 7 + t) * 16 * 28 + (h+dh) * 28 + (w+dw)]
                        idx += 1
            pidx += 1

print(f"Patches: shape={patches.shape}, range=[{patches.min():.4f}, {patches.max():.4f}]")

# Load patch projection weight
W_pp = sd["video_patch_proj.weight"].float().numpy()
b_pp = sd["video_patch_proj.bias"].float().numpy()
print(f"W_pp shape: {W_pp.shape}")

x = patches @ W_pp.T + b_pp
print(f"After patch_proj: shape={x.shape}, range=[{x.min():.4f}, {x.max():.4f}]")

# Load block 0 weights
norm1_w = sd["blocks.0.norm1.weight"].float().numpy()
norm2_w = sd["blocks.0.norm2.weight"].float().numpy()

# QKV projection - INT8 with per-row scale
qkv_raw = sd["blocks.0.attn.qkv_proj.weight"]
qkv_scale = sd["blocks.0.attn.qkv_proj.weight_scale"].float().numpy()
print(f"QKV raw: shape={qkv_raw.shape}, dtype={qkv_raw.dtype}")
print(f"QKV scale: shape={qkv_scale.shape}")

# Dequantize: each row has its own scale
qkv_deq = qkv_raw.float().numpy() * qkv_scale  # [21504, 5376] * [21504, 1] broadcast
print(f"QKV deq: shape={qkv_deq.shape}")

# Output projection
out_raw = sd["blocks.0.attn.out_proj.weight"]
out_scale = sd["blocks.0.attn.out_proj.weight_scale"].float().numpy()
print(f"Out raw: shape={out_raw.shape}, dtype={out_raw.dtype}")
out_deq = out_raw.float().numpy() * out_scale
print(f"Out deq: shape={out_deq.shape}")

# FFN fc1
fc1_raw = sd["blocks.0.mlp.fc1.weight"]
fc1_scale = sd["blocks.0.mlp.fc1.weight_scale"].float().numpy()
print(f"fc1 raw: shape={fc1_raw.shape}")
fc1_deq = fc1_raw.float().numpy() * fc1_scale

# FFN fc2
fc2_raw = sd["blocks.0.mlp.fc2.weight"]
fc2_scale = sd["blocks.0.mlp.fc2.weight_scale"].float().numpy()
print(f"fc2 raw: shape={fc2_raw.shape}")
fc2_deq = fc2_raw.float().numpy() * fc2_scale

# AdaLN
adaln_w = sd["blocks.0.adaln_proj.linear.weight"].float().numpy()
adaln_b = sd["blocks.0.adaln_proj.linear.bias"].float().numpy()

# Zero time embedding
temb = np.zeros(8, dtype=np.float32)
adaln_out = adaln_w @ temb + adaln_b

shift_msa = adaln_out[0:H]
scale_msa = adaln_out[H:2*H]
gate_msa = adaln_out[2*H:3*H]
shift_mlp = adaln_out[3*H:4*H]
scale_mlp = adaln_out[4*H:5*H]
gate_mlp = adaln_out[5*H:6*H]

# RoPE
inv_freq = 1.0 / (10000.0 ** (np.arange(0, 32, 2, dtype=np.float32) / 32))
positions = []
for t in range(7):
    for h in range(8):
        for w in range(14):
            positions.append([t, h, w])
positions = np.array(positions, dtype=np.float32)

angles = np.zeros((NUM_PATCHES, 48), dtype=np.float32)
for ax in range(3):
    for f in range(16):
        angles[:, ax*16 + f] = positions[:, ax] * inv_freq[f]

cos_sin = np.zeros((NUM_PATCHES, 96), dtype=np.float32)
cos_sin[:, :48] = np.cos(angles)
cos_sin[:, 48:] = np.sin(angles)

# DiT Block
def rmsnorm(x, weight):
    ss = np.sum(x**2, axis=-1, keepdims=True) / x.shape[-1]
    return x / np.sqrt(ss + 1e-5) * weight

# Step 1: RMSNorm
normed = rmsnorm(x, norm1_w)
print(f"\nAfter RMSNorm: range=[{normed.min():.4f}, {normed.max():.4f}]")

# AdaLN modulate
modulated = normed * (1 + scale_msa[None, :]) + shift_msa[None, :]
print(f"After AdaLN modulate: range=[{modulated.min():.4f}, {modulated.max():.4f}]")

# QKV projection: [784, H] @ [H, 3*IH] -> [784, 3*IH]
qkv = modulated @ qkv_deq.T
print(f"QKV output: shape={qkv.shape}")
qkv = qkv.reshape(NUM_PATCHES, 3, HEADS, HDIM)
q = qkv[:, 0, :, :]
k = qkv[:, 1, :, :]
v = qkv[:, 2, :, :]
print(f"Q: range=[{q.min():.4f}, {q.max():.4f}]")

# QK norm (per-head RMSNorm)
def rmsnorm_heads(x):
    # x: [N, HEADS, HDIM]
    ss = np.sum(x**2, axis=-1, keepdims=True) / x.shape[-1]
    return x / np.sqrt(ss + 1e-5)

q = rmsnorm_heads(q)
k = rmsnorm_heads(k)

# RoPE
ROPE_DIM = 48
half = ROPE_DIM // 2
cos = cos_sin[:, :ROPE_DIM][:, None, :]
sin = cos_sin[:, ROPE_DIM:][:, None, :]

q_rope = q[:, :, :ROPE_DIM].copy()
k_rope = k[:, :, :ROPE_DIM].copy()

for d in range(half):
    cos_d = cos[:, :, d]
    sin_d = sin[:, :, d]
    q_d = q_rope[:, :, d]
    q_dh = q_rope[:, :, d + half]
    k_d = k_rope[:, :, d]
    k_dh = k_rope[:, :, d + half]
    
    q_rope[:, :, d] = q_d * cos_d - q_dh * sin_d
    q_rope[:, :, d + half] = q_dh * cos_d + q_d * sin_d
    k_rope[:, :, d] = k_d * cos_d - k_dh * sin_d
    k_rope[:, :, d + half] = k_dh * cos_d + k_d * sin_d

q[:, :, :ROPE_DIM] = q_rope
k[:, :, :ROPE_DIM] = k_rope
print(f"After RoPE: Q range=[{q.min():.4f}, {q.max():.4f}]")

# Attention
scale = 1.0 / np.sqrt(HDIM)
attn_out = np.zeros((NUM_PATCHES, HEADS, HDIM), dtype=np.float32)
for h in range(HEADS):
    q_h = q[:, h, :]
    k_h = k[:, h, :]
    v_h = v[:, h, :]
    scores = q_h @ k_h.T * scale
    # Per-head softmax
    scores = scores - np.max(scores, axis=-1, keepdims=True)
    scores = np.exp(scores)
    scores = scores / np.sum(scores, axis=-1, keepdims=True)
    attn_out[:, h, :] = scores @ v_h

print(f"After attention: range=[{attn_out.min():.4f}, {attn_out.max():.4f}]")

# Output projection
attn_flat = attn_out.reshape(NUM_PATCHES, IH)
out = attn_flat @ out_deq.T
print(f"After out_proj: range=[{out.min():.4f}, {out.max():.4f}]")

# Gated residual
x_out = x + gate_msa[None, :] * out
print(f"After attn residual: range=[{x_out.min():.4f}, {x_out.max():.4f}]")

# MLP branch
normed2 = rmsnorm(x_out, norm2_w)
modulated2 = normed2 * (1 + scale_mlp[None, :]) + shift_mlp[None, :]

# FFN gate + up
gate = modulated2 @ fc1_deq[:FD].T  # [784, H] @ [H, FD] = [784, FD]
up = modulated2 @ fc1_deq[FD:].T    # [784, H] @ [H, FD] = [784, FD]

# SwiGLU
def silu(x):
    return x / (1 + np.exp(-x))

swiglu = silu(gate) * up
print(f"After SwiGLU: range=[{swiglu.min():.4f}, {swiglu.max():.4f}]")

# FFN down
ffn_out = swiglu @ fc2_deq.T
print(f"After FFN down: range=[{ffn_out.min():.4f}, {ffn_out.max():.4f}]")

# Gated residual
x_final = x_out + gate_mlp[None, :] * ffn_out
print(f"After block: range=[{x_final.min():.4f}, {x_final.max():.4f}]")

# Save for comparison
np.save("C:/Users/eman5/WuBuMM/build/ref_block0_output.npy", x_final.astype(np.float32))
np.save("C:/Users/eman5/WuBuMM/build/ref_patch_proj.npy", x.astype(np.float32))
print("\nSaved ref_block0_output.npy and ref_patch_proj.npy")
