import numpy as np
from safetensors.torch import load_file

sd = load_file("D:/code/Wan2GP/ckpts/MiniMax-H3-Turbo-MERGED.safetensors")
W_pp = sd["video_patch_proj.weight"].float().numpy()
b_pp = sd["video_patch_proj.bias"].float().numpy()

print(f"W_pp shape: {W_pp.shape}")
print(f"W_pp range: [{W_pp.min():.6f}, {W_pp.max():.6f}]")
print(f"W_pp first 10: {W_pp[0, :10]}")
print(f"b_pp shape: {b_pp.shape}")
print(f"b_pp first 10: {b_pp[:10]}")

# Check C patches
c_patches = np.fromfile("C:/Users/eman5/WuBuMM/build/c_patches.bin", dtype=np.float32)
print(f"\nC patches: shape={c_patches.shape}")
print(f"C patches range: [{c_patches.min():.4f}, {c_patches.max():.4f}]")
print(f"C patches first 10: {c_patches[:10]}")

# Manual patch projection
x = c_patches.reshape(784, 96) @ W_pp.T + b_pp
print(f"\nManual patch proj: range=[{x.min():.4f}, {x.max():.4f}]")
print(f"Manual patch proj first 10: {x[0, :10]}")
