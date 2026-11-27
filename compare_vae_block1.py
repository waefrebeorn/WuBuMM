#!/usr/bin/env python3
"""compare_vae_block1.py — Compare C vs Python VAE block-1 output."""
import numpy as np

# Load Python reference
ref = np.load(r"C:\Users\eman5\WuBuMM\build\h3_vae_block1_ref.bin")
print(f"Python ref: shape={ref.shape}, range=[{ref.min():.6f}, {ref.max():.6f}]")

# Load C output (only first 3136 tokens, before proj_out)
# The C output is [3136, 3072] which is AFTER proj_out
# The Python ref is [3136, 2048] which is BEFORE proj_out (after block 0)
# We need to compare the hidden state, not the projected output

# Actually, the C code saves the final output (after proj_out), not the intermediate hidden state
# Let me re-read the C output
import struct
with open(r"C:\Users\eman5\WuBuMM\build\h3_vae_output_v3.bin", 'rb') as f:
    dims = struct.unpack('ii', f.read(8))
    c_out = np.frombuffer(f.read(), dtype=np.float32).reshape(dims[0], dims[1])
print(f"C output: shape={c_out.shape}, range=[{c_out.min():.6f}, {c_out.max():.6f}]")

# The C output is after proj_out [3136, 3072]
# The Python ref is after block 0 but before proj_out [3136, 2048]
# We can't directly compare them. Need to either:
# 1. Save intermediate hidden state from C
# 2. Or apply proj_out to Python ref

# Let me load the proj_out weights and apply to Python ref
import sys, os
sys.path.insert(0, r"D:\code\Wan2GP")
import torch
from safetensors.torch import load_file

sd = load_file(os.path.join(r"D:\code\Wan2GP\ckpts", "MiniMax-H3-video_vae_fp16.safetensors"), device="cpu")

# Apply norm_out + proj_out to Python ref
# But wait, the C code applies norm_out AFTER all blocks, not after each block
# For 1-block comparison, we need to apply norm_out + proj_out to both

# Actually, looking at the C code more carefully:
# After the block loop, it applies norm_out (rmsnorm + bias) then proj_out
# For 1 block, this means: block_0 -> norm_out -> proj_out
# The Python ref only does block_0

# Let me apply norm_out + proj_out to the Python ref
norm_out_w = sd["decoder.norm_out.weight"].float()
norm_out_b = sd["decoder.norm_out.bias"].float()
proj_out_w = sd["decoder.proj_out.weight"].float()
proj_out_b = sd["decoder.proj_out.bias"].float()

x = torch.from_numpy(ref).float()  # [3136, 2048]

# LayerNorm (RMSNorm + bias)
ss = (x * x).mean(-1, keepdim=True)
x = x / torch.sqrt(ss + 1e-6) * norm_out_w + norm_out_b

# proj_out
x = x @ proj_out_w.T + proj_out_b  # [3136, 3072]
ref_proj = x.numpy()

print(f"Python ref (after proj): shape={ref_proj.shape}, range=[{ref_proj.min():.6f}, {ref_proj.max():.6f}]")

# Compare
diff = np.abs(c_out - ref_proj)
print(f"\nComparison:")
print(f"  max_diff: {diff.max():.6f}")
print(f"  mean_diff: {diff.mean():.6f}")
print(f"  cosine_sim: {np.dot(c_out.flatten(), ref_proj.flatten()) / (np.linalg.norm(c_out.flatten()) * np.linalg.norm(ref_proj.flatten())):.8f}")

# Check for NaN
print(f"  C NaN count: {np.isnan(c_out).sum()}")
print(f"  Ref NaN count: {np.isnan(ref_proj).sum()}")
