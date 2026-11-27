import numpy as np

# Load C weight (saved by the C code)
# The C code doesn't save the weight, but we can check the first few values
# from the debug output

# From C debug output:
# Patch weight[0..9]: 0.015402 -0.141484 0.040942 0.230457 -0.029750 -0.249840 0.129673 0.183554 0.004816 -0.036739

# From Python:
from safetensors.torch import load_file
sd = load_file("D:/code/Wan2GP/ckpts/MiniMax-H3-Turbo-MERGED.safetensors")
W_pp = sd["video_patch_proj.weight"].float().numpy()

print(f"W_pp[0..9]: {W_pp.flatten()[:10]}")
print(f"Matches C: {np.allclose(W_pp.flatten()[:10], [0.015402, -0.141484, 0.040942, 0.230457, -0.029750, -0.249840, 0.129673, 0.183554, 0.004816, -0.036739])}")

# Also check C patches
c_patches = np.fromfile("C:/Users/eman5/WuBuMM/build/c_patches.bin", dtype=np.float32)
print(f"\nC patches[0..9]: {c_patches[:10]}")

# Compute patch projection manually
x = c_patches.reshape(784, 96) @ W_pp.T[:1]  # First row of output
print(f"\nManual output[0] = {x[0, 0]:.6f}")
print(f"C code output[0] = 1.1219 (without bias)")

# Full computation
x_full = c_patches.reshape(784, 96) @ W_pp.T
print(f"Manual output range: [{x_full.min():.4f}, {x_full.max():.4f}]")
print(f"C code output range: [-7.8128, 4.1512]")
