import numpy as np

# Load C Q output (before QK norm + RoPE)
c_q_pre = np.fromfile("C:/Users/eman5/WuBuMM/build/c_q_output.bin", dtype=np.float32).reshape(784, 7168)

# Load C Q post rope (after QK norm + RoPE)
c_q_post = np.fromfile("C:/Users/eman5/WuBuMM/build/c_q_post_rope.bin", dtype=np.float32).reshape(784, 7168)

# Check if they're different
diff = np.abs(c_q_pre - c_q_post)
print(f"Q pre vs post: max_diff={diff.max():.6f}, mean_diff={diff.mean():.6f}")
print(f"Q pre first 10: {c_q_pre[0, :10]}")
print(f"Q post first 10: {c_q_post[0, :10]}")

# Check if Q post is normalized (per-head RMS should be ~1)
Q = c_q_post.reshape(784, 56, 128)
for h in range(56):
    head = Q[0, h, :]
    rms = np.sqrt(np.mean(head**2))
    if h < 5 or h in [32, 47, 55]:
        print(f"Head {h}: RMS={rms:.6f}")
