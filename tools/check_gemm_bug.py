import numpy as np
from safetensors.torch import load_file

# Load C latent
c_latent = np.fromfile("C:/Users/eman5/WuBuMM/build/c_latent.bin", dtype=np.float32)

# Patchify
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

# Load weight
sd = load_file("D:/code/Wan2GP/ckpts/MiniMax-H3-Turbo-MERGED.safetensors")
W_pp = sd["video_patch_proj.weight"].float().numpy()
b_pp = sd["video_patch_proj.bias"].float().numpy()

# Manual computation of output[0] = sum_k patches[0, k] * weight[0, k] + bias[0]
output_0 = np.dot(c_patches[0], W_pp[0]) + b_pp[0]
print(f"Manual output[0] = {output_0:.6f}")
print(f"C code output[0] = 1.1219")
print(f"Python output[0] = {c_patches[0] @ W_pp[0] + b_pp[0]:.6f}")

# Check: is the C code's output[0] = sum_k patches[0, k] * weight[0, k] + bias[0]?
# Or is it sum_k patches[0, k] * weight[0, k] (without bias)?
output_0_no_bias = np.dot(c_patches[0], W_pp[0])
print(f"Manual output[0] (no bias) = {output_0_no_bias:.6f}")

# Check output[1] = sum_k patches[0, k] * weight[1, k] + bias[1]
output_1 = np.dot(c_patches[0], W_pp[1]) + b_pp[1]
print(f"\nManual output[1] = {output_1:.6f}")
print(f"C code output[1] = 3.6786")

# Check output[2]
output_2 = np.dot(c_patches[0], W_pp[2]) + b_pp[2]
print(f"\nManual output[2] = {output_2:.6f}")
print(f"C code output[2] = 0.0311")

# Check if the bias is being added correctly
print(f"\nbias[0] = {b_pp[0]:.6f}")
print(f"bias[1] = {b_pp[1]:.6f}")
print(f"bias[2] = {b_pp[2]:.6f}")

# Check: what if the C code is using a different weight row?
# C output[0] = 1.1219, Python output[0] = 1.1816
# Difference: 1.1816 - 1.1219 = 0.0597
# bias[0] = 0.0598
# So C output[0] = Python output[0] - bias[0]!
# This means the C code is NOT adding the bias!

print(f"\nPython output[0] - bias[0] = {c_patches[0] @ W_pp[0] + b_pp[0] - b_pp[0]:.6f}")
print(f"This matches C output[0] = 1.1219!")
