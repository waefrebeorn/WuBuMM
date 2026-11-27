import struct, numpy as np

def load_bin(path):
    with open(path, 'rb') as f:
        dims = struct.unpack('ii', f.read(8))
        return np.frombuffer(f.read(), dtype=np.float32).reshape(dims[0], dims[1])

def cos_sim(a, b):
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    return float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-12))

# Load all outputs
c_fixed = load_bin('build/h3_vae_36block_fixed.bin')
c_old = load_bin('build/h3_vae_4step.bin')
torch_ref = load_bin('build/torch2_final.bin')

print("=== 36-Block Fixed VAE vs Torch Reference ===")
print(f"Fixed C vs Torch:  cos={cos_sim(c_fixed, torch_ref):.10f}")
print(f"Old C vs Torch:    cos={cos_sim(c_old, torch_ref):.10f}")
print()
print(f"Fixed C:  range=[{c_fixed.min():.4f}, {c_fixed.max():.4f}], std={c_fixed.std():.4f}")
print(f"Old C:    range=[{c_old.min():.4f}, {c_old.max():.4f}], std={c_old.std():.4f}")
print(f"Torch:    range=[{torch_ref.min():.4f}, {torch_ref.max():.4f}], std={torch_ref.std():.4f}")
print()

# Check if the RoPE fix changed anything
print(f"Fixed C vs Old C:  cos={cos_sim(c_fixed, c_old):.10f}")
print(f"Fixed C vs Old C:  max_diff={np.max(np.abs(c_fixed - c_old)):.8f}")
