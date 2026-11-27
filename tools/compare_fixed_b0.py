import struct, numpy as np

def load_bin(path):
    with open(path, 'rb') as f:
        dims = struct.unpack('ii', f.read(8))
        return np.frombuffer(f.read(), dtype=np.float32).reshape(dims[0], dims[1])

def cos_sim(a, b):
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    return float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-12))

# Load all block 0 references
c_b0 = load_bin("build/h_block_0_c.bin")
t_broken = load_bin("build/torch2_block0.bin")  # Old broken torch (in-place RoPE bug)
t_fixed = load_bin("build/torch4_block0_fixed.bin")  # Fixed torch (correct RoPE)

print("=== Block 0 Comparison (FIXED) ===")
print(f"C vs Torch-BROKEN: cos={cos_sim(c_b0[:3136], t_broken[:3136]):.10f}")
print(f"C vs Torch-FIXED: cos={cos_sim(c_b0[:3136], t_fixed[:3136]):.10f}")
print(f"Broken vs Fixed: cos={cos_sim(t_broken[:3136], t_fixed[:3136]):.10f}")
print()
print(f"C block0: range=[{c_b0[:3136].min():.4f}, {c_b0[:3136].max():.4f}], std={c_b0[:3136].std():.4f}")
print(f"Fixed block0: range=[{t_fixed[:3136].min():.4f}, {t_fixed[:3136].max():.4f}], std={t_fixed[:3136].std():.4f}")
