import numpy as np

def load_bin(path):
    with open(path, 'rb') as f:
        data = np.frombuffer(f.read(), dtype=np.float32)
    return data

a = load_bin("build/h3_video_latent_v2.bin")
b = load_bin("build/h3_video_latent_v3.bin")

print(f"v2 (GPU attn): shape={a.shape}, mean={a.mean():.4f}, std={a.std():.4f}, nz={np.count_nonzero(a)}")
print(f"v3 (CPU attn): shape={b.shape}, mean={b.mean():.4f}, std={b.std():.4f}, nz={np.count_nonzero(b)}")

dot = np.dot(a, b)
na = np.linalg.norm(a)
nb = np.linalg.norm(b)
cos = dot / (na * nb + 1e-10)
print(f"Cosine similarity: {cos:.8f}")
print(f"Max abs diff: {np.max(np.abs(a-b)):.4f}")
print(f"Mean abs diff: {np.mean(np.abs(a-b)):.4f}")
print(f"Median abs diff: {np.median(np.abs(a-b)):.6f}")

# Also compare against v1
c = load_bin("build/h3_video_latent.bin")
print(f"\n(v1: shape={c.shape}, mean={c.mean():.4f}, std={c.std():.4f})")
dot2 = np.dot(a, c)
cos2 = dot2 / (np.linalg.norm(a) * np.linalg.norm(c) + 1e-10)
print(f"v2 vs v1 cosine: {cos2:.8f}")
