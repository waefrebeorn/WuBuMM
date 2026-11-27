import numpy as np

# Load C Q output (before QK norm + RoPE) — this is the exact input to the shader
c_q_pre = np.fromfile("C:/Users/eman5/WuBuMM/build/c_q_output.bin", dtype=np.float32).reshape(784, 7168)
Q = c_q_pre.reshape(784, 56, 128)

# QK norm (per-head RMSNorm)
def rmsnorm_heads(x):
    ss = np.sum(x**2, axis=-1, keepdims=True) / x.shape[-1]
    return x / np.sqrt(ss + 1e-5)

Q_normed = rmsnorm_heads(Q)

# RoPE (same as C code)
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
    q_d = Q_rope[:, :, d].copy()
    q_dh = Q_rope[:, :, d + half].copy()
    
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

# Check first 10
print(f"\nPython first 10: {Q_post_rope[0, :10]}")
print(f"C first 10:      {c_q_post[0, :10]}")

# Find top diffs
top_idx = np.argsort(diff.flatten())[-10:]
print("\nTop 10 diffs:")
for idx in reversed(top_idx):
    row = idx // 7168
    col = idx % 7168
    head = col // 128
    dim = col % 128
    print(f"  [{row}, head={head}, dim={dim}]: Python={Q_post_rope[row,col]:.6f}, C={c_q_post[row,col]:.6f}, diff={diff[row,col]:.6f}")
