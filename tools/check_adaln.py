import numpy as np
import sys
sys.path.insert(0, "D:/code/Wan2GP")
from safetensors.torch import load_file
sd = load_file("D:/code/Wan2GP/ckpts/MiniMax-H3-Turbo-MERGED.safetensors")
table = sd["adaln_t_table"].float().numpy()
print(f"adaln_t_table shape: {table.shape}, dtype: {sd['adaln_t_table'].dtype}")
print(f"table[1024]: {table[1024]}")
print(f"table[1024] after SiLU: {1/(1+np.exp(-table[1024])) * table[1024]}")

# Also check adaln_proj weights
w = sd["blocks.0.adaln_proj.linear.weight"].float().numpy()
b = sd["blocks.0.adaln_proj.linear.bias"].float().numpy()
print(f"\nadaln_proj.linear.weight: {w.shape}, range=[{w.min():.4f}, {w.max():.4f}]")
print(f"adaln_proj.linear.bias: {b.shape}, range=[{b.min():.4f}, {b.max():.4f}]")

# Compute AdaLN params for t=1024
emb = 1 / (1 + np.exp(-table[1024])) * table[1024]  # SiLU
params = w @ emb + b
print(f"\nAdaLN params: shape={params.shape}, range=[{params.min():.4f}, {params.max():.4f}]")
print(f"shift_msa (first 50): mean={params[:5376].mean():.6f}, std={params[:5376].std():.6f}")
