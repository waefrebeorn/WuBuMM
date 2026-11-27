import struct, numpy as np

def load_bin(path):
    with open(path, 'rb') as f:
        dims = struct.unpack('ii', f.read(8))
        return np.frombuffer(f.read(), dtype=np.float32).reshape(dims[0], dims[1])

def cos_sim(a, b):
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    return float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-12))

# Load C Q before RoPE (after deinterleave, before QK norm)
c_q_before = load_bin("build/dbg_q_before_rope.bin")
c_q_after = load_bin("build/dbg_q_rope.bin")

# Load torch Q after norm (before RoPE)
q_torch_after_norm = np.load("build/torch_q_after_norm.npy")

print("=== Q Comparison ===")
print(f"C Q before RoPE vs Torch Q after norm: cos={cos_sim(c_q_before, q_torch_after_norm):.10f}")
print(f"C Q before RoPE vs C Q after RoPE: cos={cos_sim(c_q_before, c_q_after):.10f}")
print()
print(f"C Q before RoPE: range=[{c_q_before.min():.4f}, {c_q_before.max():.4f}], std={c_q_before.std():.4f}")
print(f"Torch Q after norm: range=[{q_torch_after_norm.min():.4f}, {q_torch_after_norm.max():.4f}], std={q_torch_after_norm.std():.4f}")
print(f"C Q after RoPE: range=[{c_q_after.min():.4f}, {c_q_after.max():.4f}], std={c_q_after.std():.4f}")

# Check: C Q before RoPE should NOT have unit norm (QK norm hasn't been applied yet)
# Torch Q after norm SHOULD have unit norm (QK norm applied)
# So they should be DIFFERENT

# The key question: does the C code apply QK norm correctly?
# C code: vae_apply_rope_qk_norm applies norm FIRST, then RoPE
# So C Q after RoPE = RoPE(QK_norm(Q_before))
# Torch Q after norm = QK_norm(Q_before) (no RoPE yet)

# Let me check if C Q after RoPE and Torch Q after norm have the same magnitude
# (they should, since RoPE preserves magnitude)
print(f"\nC Q before RoPE std: {c_q_before.std():.6f}")
print(f"Torch Q after norm std: {q_torch_after_norm.std():.6f}")
print(f"C Q after RoPE std: {c_q_after.std():.6f}")

# If C Q after RoPE has the same magnitude as Torch Q after norm,
# then the QK norm is correct and the issue is in RoPE
# If they have different magnitudes, the QK norm is wrong
