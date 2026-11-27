import numpy as np

# Load C block output
c_output = np.fromfile("C:/Users/eman5/WuBuMM/build/c_block0_output.bin", dtype=np.float32)
print(f"C output shape: {c_output.shape}")

# Load Python reference
ref_output = np.load("C:/Users/eman5/WuBuMM/build/ref_block0_full.npy").flatten()
print(f"Ref output shape: {ref_output.shape}")

# Compare
print(f"\nC output range: [{c_output.min():.4f}, {c_output.max():.4f}]")
print(f"Ref output range: [{ref_output.min():.4f}, {ref_output.max():.4f}]")

# Cosine similarity
cos_sim = np.dot(c_output, ref_output) / (np.linalg.norm(c_output) * np.linalg.norm(ref_output))
print(f"\nCosine similarity: {cos_sim:.6f}")

# Element-wise comparison
diff = np.abs(c_output - ref_output)
print(f"Max abs diff: {diff.max():.6f}")
print(f"Mean abs diff: {diff.mean():.6f}")

# Check first 10 elements
print(f"\nFirst 10 elements:")
print(f"  C:      {c_output[:10]}")
print(f"  Python: {ref_output[:10]}")
print(f"  Diff:   {diff[:10]}")

# Check where the biggest diffs are
top_diff_idx = np.argsort(diff)[-10:]
print(f"\nTop 10 diffs:")
for idx in top_diff_idx:
    row = idx // 5376
    col = idx % 5376
    print(f"  [{row},{col}]: C={c_output[idx]:.4f}, Python={ref_output[idx]:.4f}, diff={diff[idx]:.4f}")

# Check if the diffs are concentrated in certain rows
diff_by_row = np.zeros(784)
for i in range(784):
    diff_by_row[i] = np.max(np.abs(c_output[i*5376:(i+1)*5376] - ref_output[i*5376:(i+1)*5376]))

print(f"\nMax diff by row (top 10):")
top_rows = np.argsort(diff_by_row)[-10:]
for row in top_rows:
    print(f"  Row {row}: max_diff={diff_by_row[row]:.4f}")
