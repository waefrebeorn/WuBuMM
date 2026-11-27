import struct, numpy as np

def load_bin(path):
    with open(path, 'rb') as f:
        dims = struct.unpack('ii', f.read(8))
        return np.frombuffer(f.read(), dtype=np.float32).reshape(dims[0], dims[1])

def cos_sim(a, b):
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    return float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-12))

# Load all final outputs
c_output = load_bin("build/h3_vae_36block_fixed.bin")
t_broken = load_bin("build/torch2_final.bin")
t_fixed = load_bin("build/torch4_final_fixed.bin")

print("=== FINAL OUTPUT COMPARISON ===")
print(f"C vs Torch-BROKEN:  cos={cos_sim(c_output, t_broken):.10f}")
print(f"C vs Torch-FIXED:   cos={cos_sim(c_output, t_fixed):.10f}")
print(f"Broken vs Fixed:    cos={cos_sim(t_broken, t_fixed):.10f}")
print()
print(f"C output:     range=[{c_output.min():.4f}, {c_output.max():.4f}], std={c_output.std():.4f}")
print(f"Fixed torch:  range=[{t_fixed.min():.4f}, {t_fixed.max():.4f}], std={t_fixed.std():.4f}")
print(f"Broken torch: range=[{t_broken.min():.4f}, {t_broken.max():.4f}], std={t_broken.std():.4f}")
