import struct, numpy as np

def load_bin(path):
    with open(path, 'rb') as f:
        dims = struct.unpack('ii', f.read(8))
        return np.frombuffer(f.read(), dtype=np.float32).reshape(dims[0], dims[1])

c_b0 = load_bin('build/h_block_0_c.bin')
t_b0 = load_bin('build/torch_block0_out.bin')

# C includes register+cls tokens (3141), torch should too
print(f"C block0: shape={c_b0.shape}, range=[{c_b0.min():.6f}, {c_b0.max():.6f}]")
print(f"Torch block0: shape={t_b0.shape}, range=[{t_b0.min():.6f}, {t_b0.max():.6f}]")

# Compare only the latent tokens (first 3136)
c_latent = c_b0[:3136]
t_latent = t_b0[:3136]

a = c_latent.astype(np.float64).ravel()
b = t_latent.astype(np.float64).ravel()
cos = float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-12))
print(f"Cosine similarity (latent tokens): {cos:.10f}")
print(f"Max abs diff: {np.max(np.abs(c_latent - t_latent)):.8f}")

# Also compare post_quant
c_pq = load_bin('build/post_quant_c.bin')
t_pq = load_bin('build/torch_post_quant.bin')
a = c_pq.astype(np.float64).ravel()
b = t_pq.astype(np.float64).ravel()
cos_pq = float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-12))
print(f"\nPost_quant cosine: {cos_pq:.10f}")
print(f"Post_quant max diff: {np.max(np.abs(c_pq - t_pq)):.10f}")

# Compare x_embed
c_xe = load_bin('build/x_embed_c.bin')
t_xe = load_bin('build/torch_x_embed.bin')
a = c_xe.astype(np.float64).ravel()
b = t_xe.astype(np.float64).ravel()
cos_xe = float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-12))
print(f"\nX_embed cosine: {cos_xe:.10f}")
print(f"X_embed max diff: {np.max(np.abs(c_xe - t_xe)):.10f}")
