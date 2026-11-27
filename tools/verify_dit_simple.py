#!/usr/bin/env python3
"""Verify our GPU DiT output vs numpy reference on the SAME input."""
import numpy as np
from safetensors.torch import load_file

print("=== Verifying GPU DiT vs Numpy Reference ===")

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

# Compare with C output
# C output: After patch_proj: first 100 vals range=[-13.0970, 5.8106]
print(f"\nC output: range=[-13.0970, 5.8106]")
print(f"Our output: range=[{x_np.min():.4f}, {x_np.max():.4f}]")

# Check if they match
# C first 10: [-13.0970, 5.8106] — but this is WITHOUT bias
# Our output includes bias

# Let's compute without bias too
x_no_bias = patches_np @ W_pp.T
print(f"\nWithout bias: range=[{x_no_bias.min():.4f}, {x_no_bias.max():.4f}]")
print(f"First 5: {x_no_bias[0, :5]}")

# The C code output without bias should match x_no_bias
# C says: After patch_proj: first 100 vals range=[-13.0970, 5.8106]
# If our x_no_bias matches this, the GEMM is correct

# Save for comparison
np.save("C:/Users/eman5/WuBuMM/build/ref_patch_proj.npy", x_np)
np.save("C:/Users/eman5/WuBuMM/build/ref_patch_proj_nobias.npy", x_no_bias)
