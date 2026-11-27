import numpy as np

# Load C block output
c_block = np.fromfile("C:/Users/eman5/WuBuMM/build/c_block0_output.bin", dtype=np.float32).reshape(784, 5376)
c_block_video = c_block[:784]

# Load Python reference
ref_block = np.load("C:/Users/eman5/WuBuMM/build/ref_block0_full.npy")

print(f"C block video shape: {c_block_video.shape}")
print(f"Ref block shape: {ref_block.shape}")

# Compare
cos_sim = np.dot(c_block_video.flatten(), ref_block.flatten()) / (np.linalg.norm(c_block_video.flatten()) * np.linalg.norm(ref_block.flatten()))
print(f"\nCosine similarity: {cos_sim:.6f}")

diff = np.abs(c_block_video.flatten() - ref_block.flatten())
print(f"Max abs diff: {diff.max():.6f}")
print(f"Mean abs diff: {diff.mean():.6f}")

print(f"\nC block video[0..9]: {c_block_video[0, :10]}")
print(f"Ref block[0..9]: {ref_block[0, :10]}")

# Check if the diff is uniform or concentrated
print(f"\nC block video range: [{c_block_video.min():.4f}, {c_block_video.max():.4f}]")
print(f"Ref block range: [{ref_block.min():.4f}, {ref_block.max():.4f}]")

# Check diff by row
diff_by_row = np.zeros(784)
for i in range(784):
    diff_by_row[i] = np.max(np.abs(c_block_video[i] - ref_block[i]))

print(f"\nMax diff by row (top 10):")
top_rows = np.argsort(diff_by_row)[-10:]
for row in top_rows:
    print(f"  Row {row}: max_diff={diff_by_row[row]:.4f}")
