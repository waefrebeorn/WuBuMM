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
c_b0 = load_bin('build/h_block_0_c.bin')
t_f16_b0 = load_bin('build/torch2_block0.bin')  # FP16 attention
t_f32_b0 = load_bin('build/torch3_block0_f32.bin')  # FP32 attention

print("=== Block 0 Comparison ===")
print(f"C vs Torch-FP16:  cos={cos_sim(c_b0[:3136], t_f16_b0[:3136]):.10f}")
print(f"C vs Torch-FP32:  cos={cos_sim(c_b0[:3136], t_f32_b0[:3136]):.10f}")
print(f"FP16 vs FP32:     cos={cos_sim(t_f16_b0[:3136], t_f32_b0[:3136]):.10f}")
print()
print(f"C block0:      range=[{c_b0[:3136].min():.4f}, {c_b0[:3136].max():.4f}], std={c_b0[:3136].std():.4f}")
print(f"FP16 block0:   range=[{t_f16_b0[:3136].min():.4f}, {t_f16_b0[:3136].max():.4f}], std={t_f16_b0[:3136].std():.4f}")
print(f"FP32 block0:   range=[{t_f32_b0[:3136].min():.4f}, {t_f32_b0[:3136].max():.4f}], std={t_f32_b0[:3136].std():.4f}")
