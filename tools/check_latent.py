import numpy as np
from safetensors.torch import load_file

sd = load_file("D:/code/Wan2GP/ckpts/MiniMax-H3-Turbo-MERGED.safetensors")
W_pp = sd["video_patch_proj.weight"].float().numpy()
b_pp = sd["video_patch_proj.bias"].float().numpy()

# The C code saves the weight via wubumm_st_get_f32_direct
# Let me check what the C code actually reads

# Save the weight in the same format as C expects
W_pp_flat = W_pp.flatten()  # [H, VIDEO_CH] -> [H*VIDEO_CH]
print(f"W_pp_flat shape: {W_pp_flat.shape}")
print(f"W_pp_flat first 10: {W_pp_flat[:10]}")
print(f"W_pp_flat range: [{W_pp_flat.min():.6f}, {W_pp_flat.max():.6f}]")

# The C code uploads this to GPU, then downloads the output
# The output range is [-13.1, 5.8] but Python gives [-46.5, 39.8]
# This means either:
# 1. The weight upload is wrong
# 2. The GEMM shader is wrong
# 3. The input patches are different

# Let me check: what input would give [-13.1, 5.8] with this weight?
# If output = input @ W.T + b, and output range is [-13.1, 5.8]
# Then input @ W.T range is [-13.1 - b_max, 5.8 - b_min]
# b range is [-0.099, 0.060]
# So input @ W.T range is approximately [-13.0, 5.9]

# But our input gives [-46.5, 39.8]
# Ratio: 46.5/13.0 ≈ 3.6

# This suggests the input patches are different!
# Let me check the C patches more carefully

c_patches = np.fromfile("C:/Users/eman5/WuBuMM/build/c_patches.bin", dtype=np.float32)
print(f"\nC patches shape: {c_patches.shape}")
print(f"C patches range: [{c_patches.min():.4f}, {c_patches.max():.4f}]")
print(f"C patches mean: {c_patches.mean():.4f}")
print(f"C patches std: {c_patches.std():.4f}")

# Check Python patches (from the same latent)
c_latent = np.fromfile("C:/Users/eman5/WuBuMM/build/c_latent.bin", dtype=np.float32)
print(f"\nC latent shape: {c_latent.shape}")
print(f"C latent range: [{c_latent.min():.4f}, {c_latent.max():.4f}]")
print(f"C latent mean: {c_latent.mean():.4f}")
print(f"C latent std: {c_latent.std():.4f}")

# The C latent has range [0, 4.77] and mean 1.22
# This is NOT standard normal! Standard normal should have mean 0 and std 1
# The C gauss_rand() function might be wrong!

# Let me check what gauss_rand produces
print(f"\nC latent first 20: {c_latent[:20]}")
