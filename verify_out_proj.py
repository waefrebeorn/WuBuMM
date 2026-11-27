
import numpy as np
import struct

# Load debug data
attn_out = np.fromfile("build/debug_attn_out.bin", dtype=np.float32)
gpu_o = np.fromfile("debug_gpu_o.bin", dtype=np.float32)
bo_raw = np.fromfile("debug_bo.bin", dtype=np.uint8)

print(f"attn_out: shape={attn_out.shape}, mean={attn_out.mean():.4f}, std={attn_out.std():.4f}")
print(f"gpu_o: shape={gpu_o.shape}, mean={gpu_o.mean():.4f}, std={gpu_o.std():.4f}")
print(f"bo_raw: shape={bo_raw.shape}")

# Dimensions
NUM_PATCHES = 784
H = 5376
IH = 7168

# Reshape
attn_out_2d = attn_out.reshape(NUM_PATCHES, IH)  # [784, 7168]
gpu_o_2d = gpu_o.reshape(NUM_PATCHES, H)  # [784, 5376]

# Convert bo to int8 weights [H, IH] = [5376, 7168]
bo_int8 = bo_raw[:H*IH].astype(np.int8)
bo_2d = bo_int8.reshape(H, IH)  # [5376, 7168]

print(f"bo weights: shape={bo_2d.shape}, mean={bo_2d.mean():.4f}, std={bo_2d.std():.4f}")

# CPU reference: o = attn_out @ bo^T
# o[patch, h] = sum_k(attn_out[patch, k] * bo[h, k])
cpu_o = attn_out_2d @ bo_2d.T  # [784, 5376]

print(f"cpu_o: shape={cpu_o.shape}, mean={cpu_o.mean():.4f}, std={cpu_o.std():.4f}")

# Compare
diff = np.abs(gpu_o_2d - cpu_o)
print(f"\nComparison:")
print(f"  max_diff: {diff.max():.4f}")
print(f"  mean_diff: {diff.mean():.4f}")

# Cosine similarity
flat_gpu = gpu_o_2d.flatten()
flat_cpu = cpu_o.flatten()
cos_sim = np.dot(flat_gpu, flat_cpu) / (np.linalg.norm(flat_gpu) * np.linalg.norm(flat_cpu))
print(f"  cosine_sim: {cos_sim:.8f}")

# Check specific elements
print(f"\nFirst 5 values comparison:")
for i in range(5):
    print(f"  [{i}]: gpu={flat_gpu[i]:.4f} cpu={flat_cpu[i]:.4f} diff={abs(flat_gpu[i]-flat_cpu[i]):.4f}")

# Check if gpu_o is all zeros or has inf/nan
print(f"\ngpu_o stats: inf={np.isinf(gpu_o_2d).sum()}, nan={np.isnan(gpu_o_2d).sum()}, zero={(gpu_o_2d==0).sum()}")
print(f"cpu_o stats: inf={np.isinf(cpu_o).sum()}, nan={np.isnan(cpu_o).sum()}, zero={(cpu_o==0).sum()}")
