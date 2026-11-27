#!/usr/bin/env python3
"""Verify our GPU DiT output vs PyTorch reference on the SAME input."""
import sys, os
sys.path.insert(0, "D:/code/Wan2GP")
os.chdir("D:/code/Wan2GP")

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

print("=== Verifying GPU DiT vs PyTorch Reference ===")

# Load checkpoint
sd = load_file("D:/code/Wan2GP/ckpts/MiniMax-H3-Turbo-MERGED.safetensors")

# Generate SAME input as C code (seed 42)
np.random.seed(42)
latent = np.random.randn(7, 16, 28, 24).astype(np.float32)
patches_list = []
for t in range(7):
    for h in range(0, 16, 2):
        for w in range(0, 28, 2):
            patch = latent[t, h:h+2, w:w+2, :].flatten()
            patches_list.append(patch)
patches_np = np.stack(patches_list)  # [784, 96]
print(f"Patches: shape={patches_np.shape}")

# Apply video_patch_proj (same as C code)
W_pp = sd["video_patch_proj.weight"].float().numpy()
b_pp = sd["video_patch_proj.bias"].float().numpy()
x_np = patches_np @ W_pp.T + b_pp  # [784, 5376]
print(f"After patch_proj: shape={x_np.shape}, range=[{x_np.min():.4f}, {x_np.max():.4f}]")
print(f"First 5: {x_np[0, :5]}")

# Save for comparison with C output
np.save("C:/Users/eman5/WuBuMM/build/ref_patch_proj.npy", x_np)

# Load block 0 weights
norm1_w = sd["blocks.0.norm1.weight"].float()
qkv_w = sd["blocks.0.attn.qkv_proj.weight"].float()
out_w = sd["blocks.0.attn.out_proj.weight"].float()
q_norm_w = sd["blocks.0.attn.q_norm.weight"].float()
k_norm_w = sd["blocks.0.attn.k_norm.weight"].float()
fc1_w = sd["blocks.0.mlp.fc1.weight"].float()
fc2_w = sd["blocks.0.mlp.fc2.weight"].float()
adaln_w = sd["blocks.0.adaln_proj.linear.weight"].float()
adaln_b = sd["blocks.0.adaln_proj.linear.bias"].float()

# Time embedding
adaln_table = sd["adaln_t_table"].float()
emb = F.silu(adaln_table[1024])

# AdaLN
adaln = adaln_w @ emb + adaln_b
adaln = adaln.reshape(18, 5376)
shift_msa, scale_msa, gate_msa = adaln[0], adaln[1], adaln[2]
shift_mlp, scale_mlp, gate_mlp = adaln[3], adaln[4], adaln[5]

# Run 1 block on a SINGLE token to avoid memory issues
x_t = torch.from_numpy(x_np[:1]).unsqueeze(0)  # [1, 1, 5376]

# Attention branch
h = F.rms_norm(x_t, [5376], weight=norm1_w, eps=1e-6)
print(f"\nAfter RMSNorm: range=[{h.min().item():.4f}, {h.max().item():.4f}]")

h = h * (1.0 + scale_msa.unsqueeze(0)) + shift_msa.unsqueeze(0)
print(f"After modulate: range=[{h.min().item():.4f}, {h.max().item():.4f}]")
print(f"First 5: {h[0, 0, :5].numpy()}")

# QKV
qkv = h @ qkv_w.T
print(f"After QKV: range=[{qkv.min().item():.4f}, {qkv.max().item():.4f}]")
print(f"Q first 5: {qkv[0, 0, :5].numpy()}")

# Save intermediate for comparison
np.save("C:/Users/eman5/WuBuMM/build/ref_after_modulate.npy", h.numpy())
np.save("C:/Users/eman5/WuBuMM/build/ref_qkv.npy", qkv.numpy())

print(f"\nSaved intermediates for comparison")
