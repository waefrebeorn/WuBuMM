import struct, numpy as np
import sys

def load_bin(path):
    with open(path, 'rb') as f:
        dims = struct.unpack('ii', f.read(8))
        return np.frombuffer(f.read(), dtype=np.float32).reshape(dims[0], dims[1])

def cos_sim(a, b):
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    return float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-12))

# Load all torch reference files
torch_pq = load_bin('build/torch_post_quant.bin')
torch_xe = load_bin('build/torch_x_embed.bin')
torch_b0 = load_bin('build/torch_block0_out.bin')
torch_b35 = load_bin('build/torch_block35_out.bin')
torch_norm = load_bin('build/torch_norm_out.bin')
torch_final = load_bin('build/torch_final.bin')

# Load C files
c_pq = load_bin('build/post_quant_c.bin')
c_xe = load_bin('build/x_embed_c.bin')
c_b0 = load_bin('build/h_block_0_c.bin')
c_b35 = load_bin('build/h_block_35_c.bin')
c_final = load_bin('build/h3_vae_4step.bin')

print("=== Stage-by-Stage Comparison (C vs Torch) ===")
print(f"{'Stage':<25} {'Cosine':>12} {'Max Diff':>12} {'Mean Diff':>12}")
print("-" * 65)

# post_quant
a, b = c_pq, torch_pq
print(f"{'post_quant_conv':<25} {cos_sim(a,b):>12.8f} {np.max(np.abs(a-b)):>12.8f} {np.mean(np.abs(a-b)):>12.8f}")

# x_embed (C has 3141 rows, torch has 3136)
a, b = c_xe[:3136], torch_xe[:3136]
print(f"{'x_embed':<25} {cos_sim(a,b):>12.8f} {np.max(np.abs(a-b)):>12.8f} {np.mean(np.abs(a-b)):>12.8f}")

# block 0 (latent tokens only)
a, b = c_b0[:3136], torch_b0[:3136]
print(f"{'block0 (latent)':<25} {cos_sim(a,b):>12.8f} {np.max(np.abs(a-b)):>12.8f} {np.mean(np.abs(a-b)):>12.8f}")

# block 35 (latent tokens only)
a, b = c_b35[:3136], torch_b35[:3136]
print(f"{'block35 (latent)':<25} {cos_sim(a,b):>12.8f} {np.max(np.abs(a-b)):>12.8f} {np.mean(np.abs(a-b)):>12.8f}")

# final output
a, b = c_final, torch_final
print(f"{'final output':<25} {cos_sim(a,b):>12.8f} {np.max(np.abs(a-b)):>12.8f} {np.mean(np.abs(a-b)):>12.8f}")

print()
print("=== Output Stats ===")
print(f"C final:    range=[{c_final.min():.4f}, {c_final.max():.4f}], std={c_final.std():.4f}")
print(f"Torch final: range=[{torch_final.min():.4f}, {torch_final.max():.4f}], std={torch_final.std():.4f}")
