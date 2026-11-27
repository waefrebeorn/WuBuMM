import sys, os
sys.path.insert(0, "D:/code/Wan2GP")
os.chdir("D:/code/Wan2GP")

import numpy as np
import torch
from safetensors.torch import load_file

# Load the same latent that our C code uses
# Our C code generates random latent with seed 42
np.random.seed(42)
latent = np.random.randn(7, 16, 28, 24).astype(np.float32)  # [T, H, W, C]

# Extract patches (same as C code: 2x2 spatial patches)
patches = []
for t in range(7):
    for h in range(0, 16, 2):
        for w in range(0, 28, 2):
            patch = latent[t, h:h+2, w:w+2, :].flatten()  # [96]
            patches.append(patch)
patches = np.stack(patches)  # [784, 96]
print(f"Patches shape: {patches.shape}")
print(f"Patches first 10: {patches[0, :10]}")

# Load checkpoint
sd = load_file("D:/code/Wan2GP/ckpts/MiniMax-H3-Turbo-MERGED.safetensors")

# Get video_patch_proj weight
w = sd["blocks.0.video_patch_proj.weight"] if "blocks.0.video_patch_proj.weight" in sd else None
if w is None:
    # Try the correct key
    for k in sd.keys():
        if "video_patch" in k and "proj" in k and "weight" in k:
            print(f"Found: {k}: {sd[k].shape}")
            w = sd[k]
            break

if w is not None:
    print(f"video_patch_proj weight: {w.shape} {w.dtype}")
    w_np = w.float().numpy()
    
    # Apply projection: x = patches @ W^T
    x = patches @ w_np.T  # [784, 5376]
    print(f"After patch_proj: shape={x.shape}, first 10: {x[0, :10]}")
    print(f"Range: [{x.min():.4f}, {x.max():.4f}]")
    
    # Compare with our C output
    # Load C output
    with open("C:/Users/eman5/WuBuMM/build/h3_dit_debug.bin", "rb") as f:
        dims = np.frombuffer(f.read(8), dtype=np.int32)
        c_output = np.frombuffer(f.read(), dtype=np.float32).reshape(dims[0], dims[1])
    
    print(f"\nC output shape: {c_output.shape}")
    print(f"C output first 10: {c_output[0, :10]}")
    print(f"C output range: [{c_output.min():.4f}, {c_output.max():.4f}]")
    
    # The C output is after 1 block, so it's not directly comparable to patch_proj output
    # But we can compare the patch_proj output
    print(f"\nNote: C output is after 1 full DiT block, not directly comparable")
