import numpy as np

# Load both
c_q_post = np.fromfile("C:/Users/eman5/WuBuMM/build/c_q_post_rope.bin", dtype=np.float32).reshape(784, 7168)
ref_q_post = np.load("C:/Users/eman5/WuBuMM/build/ref_q_post_rope2.npy")

diff = np.abs(ref_q_post - c_q_post)

# Find top diffs
top_idx = np.argsort(diff.flatten())[-20:]
print("Top 20 diffs:")
for idx in reversed(top_idx):
    row = idx // 7168
    col = idx % 7168
    head = col // 128
    dim = col % 128
    print(f"  [{row}, head={head}, dim={dim}]: Python={ref_q_post[row,col]:.4f}, C={c_q_post[row,col]:.4f}, diff={diff[row,col]:.4f}")

# Check if diffs are concentrated in certain heads
for h in range(56):
    head_mask = np.zeros(7168, dtype=bool)
    head_mask[h*128:(h+1)*128] = True
    head_diff = diff[:, head_mask]
    max_d = head_diff.max()
    mean_d = head_diff.mean()
    if max_d > 1.0:
        print(f"\nHead {h}: max_diff={max_d:.4f}, mean_diff={mean_d:.4f}")

# Check if diffs are concentrated in certain dimensions
for d in range(128):
    dim_diff = diff[:, d::128]
    max_d = dim_diff.max()
    mean_d = dim_diff.mean()
    if max_d > 1.0:
        print(f"Dim {d}: max_diff={max_d:.4f}, mean_diff={mean_d:.4f}")
