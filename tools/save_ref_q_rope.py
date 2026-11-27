import numpy as np
from safetensors.torch import load_file

# Load C latent
c_latent = np.fromfile("C:/Users/eman5/WuBuMM/build/c_latent.bin", dtype=np.float32)

# Patchify
NUM_PATCHES = 784
VIDEO_CH = 96
H = 5376
IH = 7168
HEADS = 56
HDIM = 128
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
W_q = qkv_deq[:IH]

# AdaLN
adaln_w = sd["blocks.0.adaln_proj.linear.weight"].float().numpy()
adaln_b = sd["blocks.0.adaln_proj.linear.bias"].float().numpy()
temb = np.zeros(8, dtype=np.float32)
adaln_out = adaln_w @ temb + adaln_b
shift_msa = adaln_out[0:H]
scale_msa = adaln_out[H:2*H]

# RoPE
inv_freq = 1.0 / (10000.0 ** (np.arange(0, 32, 2, dtype=np.float32) / 32))
positions = []
for t in range(7):
    for h in range(8):
        for w in range(14):
            positions.append([t, h, w])
positions = np.array(positions, dtype=np.float32)

angles = np.zeros((NUM_PATCHES, 48), dtype=np.float32)
for ax in range(3):
    for f in range(16):
        angles[:, ax*16 + f] = positions[:, ax] * inv_freq[f]

cos_sin = np.zeros((NUM_PATCHES, 96), dtype=np.float32)
cos_sin[:, :48] = np.cos(angles)
cos_sin[:, 48:] = np.sin(angles)

# Forward pass
x = c_patches @ W_pp.T + b_pp

def rmsnorm(x, weight):
    ss = np.sum(x**2, axis=-1, keepdims=True) / x.shape[-1]
    return x / np.sqrt(ss + 1e-5) * weight

normed = rmsnorm(x, norm1_w)
modulated = normed * (1 + scale_msa[None, :]) + shift_msa[None, :]

# Q projection
Q = modulated @ W_q.T  # [784, IH]
Q = Q.reshape(NUM_PATCHES, HEADS, HDIM)

# QK norm (per-head RMSNorm)
def rmsnorm_heads(x):
    ss = np.sum(x**2, axis=-1, keepdims=True) / x.shape[-1]
    return x / np.sqrt(ss + 1e-5)

Q_normed = rmsnorm_heads(Q)

# RoPE
ROPE_DIM = 48
half = ROPE_DIM // 2
cos = cos_sin[:, :ROPE_DIM][:, None, :]  # [N, 1, 48]
sin = cos_sin[:, ROPE_DIM:][:, None, :]

Q_rope = Q_normed[:, :, :ROPE_DIM].copy()

for d in range(half):
    cos_d = cos[:, :, d]
    sin_d = sin[:, :, d]
    q_d = Q_rope[:, :, d]
    q_dh = Q_rope[:, :, d + half]
    
    Q_rope[:, :, d] = q_d * cos_d - q_dh * sin_d
    Q_rope[:, :, d + half] = q_dh * cos_d + q_d * sin_d

Q_normed[:, :, :ROPE_DIM] = Q_rope

# Flatten back to [N, IH]
Q_post_rope = Q_normed.reshape(NUM_PATCHES, IH)

print(f"Python Q post RoPE[0..9]: {Q_post_rope[0, :10]}")
print(f"Python Q post RoPE range: [{Q_post_rope.min():.4f}, {Q_post_rope.max():.4f}]")

# Save for comparison
np.save("C:/Users/eman5/WuBuMM/build/ref_q_post_rope.npy", Q_post_rope.astype(np.float32))
print("Saved ref_q_post_rope.npy")
