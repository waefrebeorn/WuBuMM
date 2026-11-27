import struct, numpy as np

def load_bin(path):
    with open(path, 'rb') as f:
        dims = struct.unpack('ii', f.read(8))
        return np.frombuffer(f.read(), dtype=np.float32).reshape(dims[0], dims[1])

def cos_sim(a, b):
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    return float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-12))

# Compare block 0 output (fixed vs torch)
c_b0 = load_bin('build/h_block_0_c.bin')
t_b0 = load_bin('build/torch_block0_out.bin')

a, b = c_b0[:3136], t_b0[:3136]
cos = cos_sim(a, b)
print(f"Block 0 cosine (FIXED vs torch): {cos:.10f}")
print(f"Block 0 max abs diff: {np.max(np.abs(a-b)):.8f}")
print(f"Block 0 mean abs diff: {np.mean(np.abs(a-b)):.8f}")

# Also compare with old (broken) block 0
c_b0_old = load_bin('build/h3_vae_1block_fixed.bin')  # This is the 1-block output, not intermediate
# Actually the intermediate is in h_block_0_c.bin which was overwritten by the fixed version
# Let me check if we have the old one
import os
if os.path.exists('build/h_block_0_c_old.bin'):
    c_b0_old = load_bin('build/h_block_0_c_old.bin')
    a_old = c_b0_old[:3136]
    cos_old = cos_sim(a_old, b)
    print(f"Block 0 cosine (OLD vs torch): {cos_old:.10f}")
else:
    print("(No old block 0 output saved - was overwritten by fixed version)")
