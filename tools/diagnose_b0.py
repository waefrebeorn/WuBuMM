import struct, numpy as np

def load_bin(path):
    with open(path, 'rb') as f:
        dims = struct.unpack('ii', f.read(8))
        return np.frombuffer(f.read(), dtype=np.float32).reshape(dims[0], dims[1])

# Load block 0 outputs
c_b0 = load_bin('build/h_block_0_c.bin')
t_b0 = load_bin('build/torch_block0_out.bin')

# Check per-token differences
diff = np.abs(c_b0[:3136] - t_b0[:3136])
mean_diff_per_token = diff.mean(axis=1)

# Find tokens with largest differences
worst_tokens = np.argsort(mean_diff_per_token)[-10:]
print("Tokens with largest mean absolute diff:")
for idx in worst_tokens:
    print(f"  Token {idx}: mean_diff={mean_diff_per_token[idx]:.6f}, c_range=[{c_b0[idx].min():.4f}, {c_b0[idx].max():.4f}], t_range=[{t_b0[idx].min():.4f}, {t_b0[idx].max():.4f}]")

# Check if the difference is systematic (same direction) or random
# If systematic, it's a structural bug. If random, it's a precision issue.
c_flat = c_b0[:3136].astype(np.float64).ravel()
t_flat = t_b0[:3136].astype(np.float64).ravel()
residual = c_flat - t_flat
print(f"\nResidual stats: mean={residual.mean():.8f}, std={residual.std():.8f}")
print(f"Residual / C magnitude: {np.abs(residual).mean() / np.abs(c_flat).mean():.6f}")

# Check correlation per dimension
dim_corrs = []
for d in range(2048):
    corr = np.corrcoef(c_b0[:3136, d], t_b0[:3136, d])[0,1]
    dim_corrs.append(corr)
dim_corrs = np.array(dim_corrs)
print(f"\nPer-dimension correlation: mean={dim_corrs.mean():.6f}, min={dim_corrs.min():.6f}, max={dim_corrs.max():.6f}")
print(f"Dimensions with corr < 0.9: {np.sum(dim_corrs < 0.9)}")
print(f"Dimensions with corr < 0.5: {np.sum(dim_corrs < 0.5)}")
print(f"Dimensions with corr < 0.0: {np.sum(dim_corrs < 0.0)}")
