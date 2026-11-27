import numpy as np
from safetensors.torch import load_file

sd = load_file("D:/code/Wan2GP/ckpts/MiniMax-H3-Turbo-MERGED.safetensors")
W_pp = sd["video_patch_proj.weight"].float().numpy()
b_pp = sd["video_patch_proj.bias"].float().numpy()

# Load C patches
c_patches = np.fromfile("C:/Users/eman5/WuBuMM/build/c_patches.bin", dtype=np.float32).reshape(784, 96)

print(f"W_pp shape: {W_pp.shape}")
print(f"C patches shape: {c_patches.shape}")

# Compute patch projection
x = c_patches @ W_pp.T + b_pp
print(f"\nPython output range: [{x.min():.4f}, {x.max():.4f}]")
print(f"C code output range: [-7.8023, 4.1827] (with bias)")

# Without bias
x_no_bias = c_patches @ W_pp.T
print(f"Python output range (no bias): [{x_no_bias.min():.4f}, {x_no_bias.max():.4f}]")
print(f"C code output range (no bias): [-7.8128, 4.1512]")

# Compare first few values
print(f"\nPython output[0..9] (no bias): {x_no_bias[0, :10]}")
print(f"C code output[0..9] (no bias): [1.1219, 3.6786, 0.0311, 3.1211, -1.1461, 0.5801, 2.5527, -0.2756, 2.3581, 1.7153]")

# Check ratio
print(f"\nRatio (Python/C) for output[0]: {x_no_bias[0, 0] / 1.1219:.4f}")
print(f"Ratio (Python/C) for output[1]: {x_no_bias[0, 1] / 3.6786:.4f}")
print(f"Ratio (Python/C) for output[2]: {x_no_bias[0, 2] / 0.0311:.4f}")
