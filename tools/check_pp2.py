import numpy as np
from safetensors.torch import load_file

# Load C latent
c_latent = np.fromfile("C:/Users/eman5/WuBuMM/build/c_latent.bin", dtype=np.float32)

# Patchify exactly like C code
NUM_PATCHES = 784
VIDEO_CH = 96
c_patches = np.zeros((NUM_PATCHES, VIDEO_CH), dtype=np.float32)
pidx = 0
for t in range(7):
    for h in range(0, 16, 2):
        for w in range(0, 28, 2):
            idx = 0
            for c in range(24):
                for dh in range(2):
                    for dw in range(2):
                        c_patches[pidx, idx] = c_latent[(c * 7 + t) * 16 * 28 + (h+dh) * 28 + (w+dw)]
                        idx += 1
            pidx += 1

print(f"C patches: shape={c_patches.shape}")
print(f"C patches first 10: {c_patches[0, :10]}")
print(f"C patches range: [{c_patches.min():.4f}, {c_patches.max():.4f}]")

# Load weight
sd = load_file("D:/code/Wan2GP/ckpts/MiniMax-H3-Turbo-MERGED.safetensors")
W_pp = sd["video_patch_proj.weight"].float().numpy()
b_pp = sd["video_patch_proj.bias"].float().numpy()

print(f"\nW_pp shape: {W_pp.shape}")
print(f"W_pp first 10: {W_pp.flatten()[:10]}")
print(f"W_pp range: [{W_pp.min():.6f}, {W_pp.max():.6f}]")

# Manual patch projection
x = c_patches @ W_pp.T + b_pp
print(f"\nPython patch_proj: shape={x.shape}")
print(f"Python patch_proj first 10: {x[0, :10]}")
print(f"Python patch_proj range: [{x.min():.4f}, {x.max():.4f}]")

# Now let me check: the C code output range is [-7.8, 4.2]
# What weight would produce this?
# If x = patches @ W.T + b, and x_range = [-7.8, 4.2]
# Then patches @ W.T range = [-7.8 - 0.06, 4.2 + 0.10] = [-7.86, 4.30]
# Python gives [-40.5, 31.8]
# Ratio: 40.5/7.86 ≈ 5.15

# This is suspicious. Let me check if the weight is being scaled incorrectly.
# Maybe the C code is uploading only a fraction of the weight?

# Check: what if the C code uploads the weight as F16 instead of F32?
# The weight is F32 in the checkpoint, but maybe the C code reads it as F16?
import struct

# Read the raw weight file to check
# Actually, let me check if wubumm_st_get_f32_direct is working correctly
# by comparing the first few values

# The C code prints: "Patch weight (CPU): first 100 vals range=[-0.384898, 0.331952]"
# Let me check if this matches the first 100 values of W_pp
print(f"\nW_pp first 100 range: [{W_pp.flatten()[:100].min():.6f}, {W_pp.flatten()[:100].max():.6f}]")

# If the C code's "Patch weight (CPU)" range is [-0.38, 0.33]
# and Python's W_pp first 100 range is different, then the weight loading is wrong!
