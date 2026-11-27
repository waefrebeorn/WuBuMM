import sys
sys.path.insert(0, "D:/code/Wan2GP")
from safetensors.torch import load_file
import numpy as np

sd = load_file("D:/code/Wan2GP/ckpts/MiniMax-H3-Turbo-MERGED.safetensors")

# Check qkv weight for block 0
w = sd["blocks.0.attn.qkv_proj.weight"].numpy()
scale = sd["blocks.0.attn.qkv_proj.weight_scale"].numpy()
print(f"qkv weight shape: {w.shape}, dtype: {w.dtype}")
print(f"qkv scale shape: {scale.shape}")
print(f"qkv scale range: [{scale.min():.6f}, {scale.max():.6f}]")

# Dequantize
dequant = w.astype(np.float32) * scale
print(f"Dequantized weight range: [{dequant.min():.4f}, {dequant.max():.4f}]")
print(f"Dequantized weight std: {dequant.std():.4f}")

# Check norm1 weight
n1 = sd["blocks.0.norm1.weight"].float().numpy()
print(f"\nnorm1 weight shape: {n1.shape}, dtype: {n1.dtype}")
print(f"norm1 weight range: [{n1.min():.4f}, {n1.max():.4f}]")

# Check adaln_proj
adaln_w = sd["blocks.0.adaln_proj.linear.weight"].numpy()
adaln_b = sd["blocks.0.adaln_proj.linear.bias"].numpy()
print(f"\nadaln weight shape: {adaln_w.shape}")
print(f"adaln bias shape: {adaln_b.shape}")
print(f"adaln weight range: [{adaln_w.min():.6f}, {adaln_w.max():.6f}]")
print(f"adaln bias range: [{adaln_b.min():.6f}, {adaln_b.max():.6f}]")

# Compute AdaLN params for the actual time embedding at step 0
# The time embedding comes from adaln_t_table[timestep]
adaln_table = sd["adaln_t_table"].numpy()  # [1025, 8]
print(f"\nadaln_t_table shape: {adaln_table.shape}")

# For step 0 (t=1024 in the 4-step schedule)
t_idx = 1024
emb = adaln_table[t_idx]
print(f"\nTime embedding (t={t_idx}): {emb}")
# Apply SiLU
emb_silu = emb / (1 + np.exp(-emb))
print(f"After SiLU: {emb_silu}")

params = adaln_w @ emb_silu + adaln_b
video_params = params[:32256]
print(f"\nAdaLN params (actual emb):")
print(f"  shift_msa: mean={video_params[0:5376].mean():.6f}")
print(f"  scale_msa: mean={video_params[5376:2*5376].mean():.6f}")
print(f"  gate_msa: mean={video_params[2*5376:3*5376].mean():.6f}")
print(f"  shift_mlp: mean={video_params[3*5376:4*5376].mean():.6f}")
print(f"  scale_mlp: mean={video_params[4*5376:5*5376].mean():.6f}")
print(f"  gate_mlp: mean={video_params[5*5376:6*5376].mean():.6f}")

# Check: what does the AdaLN mod shader expect?
# Our C code computes: params[i] = adaln_b[i] + sum_k adaln_w[i*TE+k] * emb[k]
# But the weight is stored as [96768, 8] so adaln_w[i*TE+k] = weight[i, k]
# Then params = weight @ emb + bias
# This matches what we computed above

# The issue: our C code loads adaln_w as [ADALN_SZ, TE] = [96768, 8]
# and computes params[i] = adaln_b[i] + sum_k adaln_w[i*TE+k] * emb[k]
# This is correct
print(f"\nVerification: adaln_w[0,:] @ emb_silu + adaln_b[0] = {adaln_w[0,:] @ emb_silu + adaln_b[0]:.6f}")
print(f"params[0] = {params[0]:.6f}")

