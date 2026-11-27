import numpy as np

# Load C modulated input (exact same as C code uses)
c_mod = np.fromfile("C:/Users/eman5/WuBuMM/build/c_modulated.bin", dtype=np.float32).reshape(784, 5376)

# Load Q weight from checkpoint
from safetensors.torch import load_file
sd = load_file("D:/code/Wan2GP/ckpts/MiniMax-H3-Turbo-MERGED.safetensors")
qkv_raw = sd["blocks.0.attn.qkv_proj.weight"]
qkv_scale = sd["blocks.0.attn.qkv_proj.weight_scale"].float().numpy()
qkv_deq = qkv_raw.float().numpy() * qkv_scale
W_q = qkv_deq[:7168]  # [IH, H]

# Compute Q = modulated @ W_q.T
Q = c_mod @ W_q.T  # [784, IH]
Q = Q.reshape(784, 56, 128)  # [N, HEADS, HDIM]

# QK norm (per-head RMSNorm)
def rmsnorm_heads(x):
    ss = np.sum(x**2, axis=-1, keepdims=True) / x.shape[-1]
    return x / np.sqrt(ss + 1e-5)

Q_normed = rmsnorm_heads(Q)

# RoPE
inv_freq = 1.0 / (10000.0 ** (np.arange(0, 32, 2, dtype=np.float32) / 32))
positions = []
for t in range(7):
    for h in range(8):
        for w in range(14):
            positions.append([t, h, w])
positions = np.array(positions, dtype=np.float32)

angles = np.zeros((784, 48), dtype=np.float32)
for ax in range(3):
    for f in range(16):
        angles[:, ax*16 + f] = positions[:, ax] * inv_freq[f]

cos_sin = np.zeros((784, 96), dtype=np.float32)
cos_sin[:, :48] = np.cos(angles)
cos_sin[:, 48:] = np.sin(angles)

ROPE_DIM = 48
half = ROPE_DIM // 2
cos = cos_sin[:, :ROPE_DIM][:, None, :]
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
Q_post_rope = Q_normed.reshape(784, 7168)

# Load C Q post rope
c_q_post = np.fromfile("C:/Users/eman5/WuBuMM/build/c_q_post_rope.bin", dtype=np.float32).reshape(784, 7168)

# Compare
diff = np.abs(Q_post_rope - c_q_post)
print(f"Max abs diff: {diff.max():.6f}")
print(f"Mean abs diff: {diff.mean():.6f}")

cos_sim = np.dot(Q_post_rope.flatten(), c_q_post.flatten()) / (np.linalg.norm(Q_post_rope.flatten()) * np.linalg.norm(c_q_post.flatten()))
print(f"Cosine similarity: {cos_sim:.6f}")

# Find where biggest diffs are
top_idx = np.argsort(diff.flatten())[-10:]
print("\nTop 10 diffs:")
for idx in reversed(top_idx):
    row = idx // 7168
    col = idx % 7168
    head = col // 128
    dim = col % 128
    print(f"  [{row}, head={head}, dim={dim}]: Python={Q_post_rope[row,col]:.6f}, C={c_q_post[row,col]:.6f}, diff={diff[row,col]:.6f}")

# Check heads 32 and 47 specifically
for h in [32, 47]:
    head_diff = diff[:, h*128:(h+1)*128]
    print(f"\nHead {h}: max_diff={head_diff.max():.6f}, mean_diff={head_diff.mean():.6f}")
