import numpy as np
from safetensors.torch import load_file

# Load C latent
c_latent = np.fromfile("C:/Users/eman5/WuBuMM/build/c_latent.bin", dtype=np.float32)

# Patchify
NUM_PATCHES = 784
VIDEO_CH = 96
H = 5376
IH = 7168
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

# Load weights
sd = load_file("D:/code/Wan2GP/ckpts/MiniMax-H3-Turbo-MERGED.safetensors")
W_pp = sd["video_patch_proj.weight"].float().numpy()
b_pp = sd["video_patch_proj.bias"].float().numpy()
norm1_w = sd["blocks.0.norm1.weight"].float().numpy()

# QKV weight
qkv_raw = sd["blocks.0.attn.qkv_proj.weight"]
qkv_scale = sd["blocks.0.attn.qkv_proj.weight_scale"].float().numpy()
qkv_deq = qkv_raw.float().numpy() * qkv_scale

# Split into Q, K, V
W_q = qkv_deq[:IH]  # [IH, H]
W_k = qkv_deq[IH:2*IH]
W_v = qkv_deq[2*IH:3*IH]

# AdaLN
adaln_w = sd["blocks.0.adaln_proj.linear.weight"].float().numpy()
adaln_b = sd["blocks.0.adaln_proj.linear.bias"].float().numpy()
temb = np.zeros(8, dtype=np.float32)
adaln_out = adaln_w @ temb + adaln_b

shift_msa = adaln_out[0:H]
scale_msa = adaln_out[H:2*H]

# Forward pass
x = c_patches @ W_pp.T + b_pp

def rmsnorm(x, weight):
    ss = np.sum(x**2, axis=-1, keepdims=True) / x.shape[-1]
    return x / np.sqrt(ss + 1e-5) * weight

normed = rmsnorm(x, norm1_w)
modulated = normed * (1 + scale_msa[None, :]) + shift_msa[None, :]

# Q projection
Q = modulated @ W_q.T  # [784, IH]
print(f"Python Q[0..9]: {Q[0, :10]}")
print(f"Python Q range: [{Q.min():.4f}, {Q.max():.4f}]")

# Save Q for comparison
np.save("C:/Users/eman5/WuBuMM/build/ref_q.npy", Q.astype(np.float32))

# Compare with C Q output
c_q = np.fromfile("C:/Users/eman5/WuBuMM/build/c_q_output.bin", dtype=np.float32)
print(f"\nC Q[0..9]: {c_q[:10]}")
print(f"C Q range: [{c_q.min():.4f}, {c_q.max():.4f}]")

# Cosine similarity
cos_sim = np.dot(Q.flatten(), c_q) / (np.linalg.norm(Q.flatten()) * np.linalg.norm(c_q))
print(f"\nCosine similarity: {cos_sim:.6f}")

# Element-wise diff
diff = np.abs(Q.flatten() - c_q)
print(f"Max abs diff: {diff.max():.6f}")
print(f"Mean abs diff: {diff.mean():.6f}")
