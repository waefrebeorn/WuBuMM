import sys
sys.path.insert(0, "D:/code/Wan2GP")
from safetensors.torch import load_file
import numpy as np
import torch

sd = load_file("D:/code/Wan2GP/ckpts/MiniMax-H3-Turbo-MERGED.safetensors")

# Generate same input
np.random.seed(42)
latent = np.random.randn(7, 16, 28, 24).astype(np.float32)
patches = []
for t in range(7):
    for h in range(0, 16, 2):
        for w in range(0, 28, 2):
            patch = latent[t, h:h+2, w:w+2, :].flatten()
            patches.append(patch)
patches = np.stack(patches)

# Compute patch_proj without bias
W = sd["video_patch_proj.weight"].float()
patches_t = torch.from_numpy(patches)
result = patches_t @ W.T  # [784, 5376]

print(f"PyTorch patches @ W.T (no bias):")
print(f"  Range: [{result.min().item():.4f}, {result.max().item():.4f}]")
print(f"  First 10: {result[0, :10].numpy()}")

# C output: [-13.0970, 5.8106]
print(f"\nC GEMM output (no bias): [-13.0970, 5.8106]")
print(f"These should match but don't!")
print(f"\nPossible causes:")
print(f"  1. Weight layout mismatch (C uses [N,K] = [5376, 96], PyTorch uses [5376, 96])")
print(f"  2. GEMM shader convention mismatch")
print(f"  3. Input patches extracted differently")

# Check: does the C code extract patches the same way?
# C code extracts: for t, for h in 0,2,4,..., for w in 0,2,4,...: patch = latent[t, h:h+2, w:w+2, :].flatten()
# This is the same as our Python code

# Check first few values
print(f"\nPatches[0, :10]: {patches[0, :10]}")
print(f"W[0, :10]: {W[0, :10].numpy()}")
print(f"Manual dot product: {(patches_t[0] * W[0]).sum().item():.4f}")
print(f"PyTorch result[0,0]: {result[0, 0].item():.4f}")
