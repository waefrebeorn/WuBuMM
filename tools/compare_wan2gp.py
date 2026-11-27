import struct, numpy as np

def load_bin(path):
    with open(path, 'rb') as f:
        dims = struct.unpack('ii', f.read(8))
        return np.frombuffer(f.read(), dtype=np.float32).reshape(dims[0], dims[1])

def cos_sim(a, b):
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    return float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-12))

# Load Wan2GP-accurate torch reference
t2_b0 = load_bin('build/torch2_block0.bin')
t2_final = load_bin('build/torch2_final.bin')

# Load C code output
c_b0 = load_bin('build/h_block_0_c.bin')
c_final = load_bin('build/h3_vae_4step.bin')

# Also load old torch reference for comparison
t_b0 = load_bin('build/torch_block0_out.bin')

print("=== Comparison: C vs Wan2GP-accurate torch reference ===")
print(f"{'Stage':<25} {'C vs Torch2':>15} {'C vs Old Torch':>15}")
print("-" * 60)

# Block 0
a, b = c_b0[:3136], t2_b0[:3136]
cos2 = cos_sim(a, b)
a2, b2 = c_b0[:3136], t_b0[:3136]
cos_old = cos_sim(a2, b2)
print(f"{'block0':<25} {cos2:>15.10f} {cos_old:>15.10f}")

# Final
a, b = c_final, t2_final
cos2f = cos_sim(a, b)
a2, b2 = c_final, load_bin('build/torch_final.bin')
cos_oldf = cos_sim(a2, b2)
print(f"{'final':<25} {cos2f:>15.10f} {cos_oldf:>15.10f}")

print(f"\n=== Output Stats ===")
print(f"C final:      range=[{c_final.min():.4f}, {c_final.max():.4f}], std={c_final.std():.4f}")
print(f"Torch2 final: range=[{t2_final.min():.4f}, {t2_final.max():.4f}], std={t2_final.std():.4f}")
print(f"Old torch:    range=[{load_bin('build/torch_final.bin').min():.4f}, {load_bin('build/torch_final.bin').max():.4f}], std={load_bin('build/torch_final.bin').std():.4f}")
