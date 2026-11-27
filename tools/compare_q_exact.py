import numpy as np
from safetensors.torch import load_file

# Load C modulated input
c_mod = np.fromfile("C:/Users/eman5/WuBuMM/build/c_modulated.bin", dtype=np.float32).reshape(784, 5376)
print(f"C modulated shape: {c_mod.shape}")
print(f"C modulated first 10: {c_mod[0, :10]}")

# Load Q weight
sd = load_file("D:/code/Wan2GP/ckpts/MiniMax-H3-Turbo-MERGED.safetensors")
qkv_raw = sd["blocks.0.attn.qkv_proj.weight"]
qkv_scale = sd["blocks.0.attn.qkv_proj.weight_scale"].float().numpy()
qkv_deq = qkv_raw.float().numpy() * qkv_scale
W_q = qkv_deq[:7168]  # [IH, H]

print(f"W_q shape: {W_q.shape}")

# Compute Q = modulated @ W_q.T
Q = c_mod @ W_q.T  # [784, IH]
print(f"\nPython Q first 10: {Q[0, :10]}")
print(f"Python Q range: [{Q.min():.4f}, {Q.max():.4f}]")

# Load C Q output
c_q = np.fromfile("C:/Users/eman5/WuBuMM/build/c_q_output.bin", dtype=np.float32).reshape(784, 7168)
print(f"\nC Q first 10: {c_q[0, :10]}")
print(f"C Q range: [{c_q.min():.4f}, {c_q.max():.4f}]")

# Compare
diff = np.abs(Q - c_q)
print(f"\nMax abs diff: {diff.max():.6f}")
print(f"Mean abs diff: {diff.mean():.6f}")

# Cosine similarity
cos_sim = np.dot(Q.flatten(), c_q.flatten()) / (np.linalg.norm(Q.flatten()) * np.linalg.norm(c_q.flatten()))
print(f"Cosine similarity: {cos_sim:.6f}")

# Check if diff is uniform or concentrated
rel_diff = diff / (np.abs(Q) + 1e-10)
print(f"Max relative diff: {rel_diff.max():.6f}")
print(f"Mean relative diff: {rel_diff.mean():.6f}")

# Check first element in detail
print(f"\nElement [0,0]: Python={Q[0,0]:.10f}, C={c_q[0,0]:.10f}, diff={diff[0,0]:.10f}")
