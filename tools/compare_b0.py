import struct, numpy as np

def load_bin(path):
    with open(path, 'rb') as f:
        dims = struct.unpack('ii', f.read(8))
        return np.frombuffer(f.read(), dtype=np.float32).reshape(dims[0], dims[1])

# Compare block 0 output
c_b0 = load_bin('build/h_block_0_c.bin')
t_b0 = load_bin('build/torch_block0_out.bin')

a = c_b0[:3136].astype(np.float64).ravel()
b = t_b0[:3136].astype(np.float64).ravel()
cos = float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-12))
print(f"Block 0 cosine similarity: {cos:.10f}")
print(f"Block 0 max abs diff: {np.max(np.abs(c_b0[:3136] - t_b0[:3136])):.8f}")
print(f"Block 0 mean abs diff: {np.mean(np.abs(c_b0[:3136] - t_b0[:3136])):.8f}")

# Also check register tokens
a_reg = c_b0[3136:].astype(np.float64).ravel()
b_reg = t_b0[3136:].astype(np.float64).ravel()
cos_reg = float(np.dot(a_reg,b_reg)/(np.linalg.norm(a_reg)*np.linalg.norm(b_reg)+1e-12))
print(f"Register+cls tokens cosine: {cos_reg:.10f}")
