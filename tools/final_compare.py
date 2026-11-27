import struct, numpy as np

def load_bin(path):
    with open(path, 'rb') as f:
        dims = struct.unpack('ii', f.read(8))
        return np.frombuffer(f.read(), dtype=np.float32).reshape(dims[0], dims[1])

def cos_sim(a, b):
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    return float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-12))

# Load both outputs
pt = load_bin("build/h3_vae_pytorch_1to1.bin")
# Use the 36block_fixed from earlier (that one completed fully)
c = load_bin("build/h3_vae_36block_fixed.bin")

print(f"PyTorch: shape={pt.shape}, range=[{pt.min():.4f}, {pt.max():.4f}], std={pt.std():.4f}")
print(f"C:       shape={c.shape}, range=[{c.min():.4f}, {c.max():.4f}], std={c.std():.4f}")
print(f"C vs PyTorch: cos={cos_sim(c, pt):.10f}")
print(f"Max abs diff: {np.max(np.abs(c - pt)):.6f}")
print(f"Mean abs diff: {np.mean(np.abs(c - pt)):.6f}")
