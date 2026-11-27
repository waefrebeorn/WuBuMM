import numpy as np
from safetensors.torch import load_file

# Load C latent
c_latent = np.fromfile("C:/Users/eman5/WuBuMM/build/c_latent.bin", dtype=np.float32)

# Patchify
NUM_PATCHES = 784
VIDEO_CH = 96
H = 5376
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

# Load weight and bias
sd = load_file("D:/code/Wan2GP/ckpts/MiniMax-H3-Turbo-MERGED.safetensors")
W_pp = sd["video_patch_proj.weight"].float().numpy()
b_pp = sd["video_patch_proj.bias"].float().numpy()
norm1_w = sd["blocks.0.norm1.weight"].float().numpy()

# Patch projection
x = c_patches @ W_pp.T + b_pp

# RMSNorm
def rmsnorm(x, weight):
    ss = np.sum(x**2, axis=-1, keepdims=True) / x.shape[-1]
    return x / np.sqrt(ss + 1e-5) * weight

normed = rmsnorm(x, norm1_w)

print(f"Python RMSNorm first 10: {normed[0, :10]}")
print(f"Python RMSNorm range: [{normed.min():.4f}, {normed.max():.4f}]")

# Now let me check: the C code's "After RMSNorm" debug shows:
# "After RMSNorm: range=[-20.3350, 18.0848], zeros=0 (0.0%)"
# This matches Python's range. But do the specific values match?

# I need the C code's actual RMSNorm output values to compare
# Let me save the Python RMSNorm output for comparison
np.save("C:/Users/eman5/WuBuMM/build/ref_rmsnorm.npy", normed.astype(np.float32))
print("Saved ref_rmsnorm.npy")
