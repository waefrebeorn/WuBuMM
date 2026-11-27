import struct, numpy as np

def load_bin(path):
    with open(path, 'rb') as f:
        dims = struct.unpack('ii', f.read(8))
        return np.frombuffer(f.read(), dtype=np.float32).reshape(dims[0], dims[1])

# X_embed comparison - C has [3141, 2048] (with reg+cls), torch has [3136, 2048] (latents only)
c_xe = load_bin('build/x_embed_c.bin')
t_xe = load_bin('build/torch_x_embed.bin')
print(f"C x_embed: shape={c_xe.shape}")
print(f"Torch x_embed: shape={t_xe.shape}")

# Compare only first 3136 rows (latent tokens)
a = c_xe[:3136].astype(np.float64).ravel()
b = t_xe[:3136].astype(np.float64).ravel()
cos_xe = float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-12))
print(f"X_embed cosine (first 3136 rows): {cos_xe:.10f}")
print(f"X_embed max diff: {np.max(np.abs(c_xe[:3136] - t_xe[:3136])):.10f}")

# Check register tokens in C
print(f"\nC register tokens (rows 3136-3139):")
for i in range(4):
    row = c_xe[3136+i]
    print(f"  reg[{i}]: mean={row.mean():.6f}, std={row.std():.6f}, range=[{row.min():.6f}, {row.max():.6f}]")
print(f"C cls token (row 3140): mean={c_xe[3140].mean():.6f}, std={c_xe[3140].std():.6f}")
