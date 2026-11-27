import numpy as np

# Load C Q output
c_q = np.fromfile("C:/Users/eman5/WuBuMM/build/c_q_output.bin", dtype=np.float32).reshape(884, 7168)
print(f"C Q shape: {c_q.shape}")

# Take only video tokens (first 784 rows)
c_q_video = c_q[:784]
print(f"C Q video shape: {c_q_video.shape}")

# Load Python Q output
ref_q = np.load("C:/Users/eman5/WuBuMM/build/ref_q.npy")
print(f"Ref Q shape: {ref_q.shape}")

# Compare
cos_sim = np.dot(c_q_video.flatten(), ref_q.flatten()) / (np.linalg.norm(c_q_video.flatten()) * np.linalg.norm(ref_q.flatten()))
print(f"\nCosine similarity: {cos_sim:.6f}")

diff = np.abs(c_q_video.flatten() - ref_q.flatten())
print(f"Max abs diff: {diff.max():.6f}")
print(f"Mean abs diff: {diff.mean():.6f}")

print(f"\nC Q video[0..9]: {c_q_video[0, :10]}")
print(f"Ref Q[0..9]: {ref_q[0, :10]}")

# Check text tokens
c_q_text = c_q[784:]
print(f"\nC Q text tokens range: [{c_q_text.min():.4f}, {c_q_text.max():.4f}]")
