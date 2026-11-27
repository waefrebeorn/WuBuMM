import sys, os
sys.path.insert(0, "D:/code/Wan2GP")
os.chdir("D:/code/Wan2GP")

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

sd = load_file("D:/code/Wan2GP/ckpts/MiniMax-H3-Turbo-MERGED.safetensors")

H = 5376
INNER = 7168
HEADS = 56
HDIM = 128
FD = 14336

# Generate same input as C code
np.random.seed(42)
latent = np.random.randn(7, 16, 28, 24).astype(np.float32)
patches = []
for t in range(7):
    for h in range(0, 16, 2):
        for w in range(0, 28, 2):
            patch = latent[t, h:h+2, w:w+2, :].flatten()
            patches.append(patch)
patches = np.stack(patches)

# Apply video_patch_proj
w_pp = sd["video_patch_proj.weight"].float().numpy()
b_pp = sd["video_patch_proj.bias"].float().numpy()
x = patches @ w_pp.T + b_pp
x = x.astype(np.float32)

print(f"After patch_proj: shape={x.shape}, range=[{x.min():.4f}, {x.max():.4f}]")
print(f"First 10: {x[0, :10]}")

# Load block 0 weights
norm1_w = sd["blocks.0.norm1.weight"].float()
norm2_w = sd["blocks.0.norm2.weight"].float()
qkv_w = sd["blocks.0.attn.qkv_proj.weight"].float()
out_w = sd["blocks.0.attn.out_proj.weight"].float()
q_norm_w = sd["blocks.0.attn.q_norm.weight"].float()
k_norm_w = sd["blocks.0.attn.k_norm.weight"].float()
fc1_w = sd["blocks.0.mlp.fc1.weight"].float()
fc2_w = sd["blocks.0.mlp.fc2.weight"].float()
adaln_w = sd["blocks.0.adaln_proj.linear.weight"].float()
adaln_b = sd["blocks.0.adaln_proj.linear.bias"].float()

# Time embedding
adaln_table = sd["adaln_t_table"].float()
emb = F.silu(adaln_table[1024])

# AdaLN projection
adaln_out = adaln_w @ emb + adaln_b  # [96768]
adaln_out = adaln_out.reshape(18, 5376)

shift_msa = adaln_out[0].numpy()
scale_msa = adaln_out[1].numpy()
gate_msa = adaln_out[2].numpy()
shift_mlp = adaln_out[3].numpy()
scale_mlp = adaln_out[4].numpy()
gate_mlp = adaln_out[5].numpy()

print(f"\nAdaLN params:")
print(f"  shift_msa: mean={shift_msa.mean():.6f}, std={shift_msa.std():.6f}")
print(f"  scale_msa: mean={scale_msa.mean():.6f}, std={scale_msa.std():.6f}")

# Run 1 block
x_t = torch.from_numpy(x).unsqueeze(0)  # [1, 784, 5376]

# Attention branch
h = F.rms_norm(x_t, [5376], weight=norm1_w, eps=1e-6)
print(f"\nAfter RMSNorm: range=[{h.min().item():.4f}, {h.max().item():.4f}]")
print(f"First 10: {h[0, 0, :10].numpy()}")

# Modulate
h = h * (1.0 + torch.from_numpy(scale_msa).unsqueeze(0)) + torch.from_numpy(shift_msa).unsqueeze(0)
print(f"After modulate: range=[{h.min().item():.4f}, {h.max().item():.4f}]")
print(f"First 10: {h[0, 0, :10].numpy()}")

# QKV
qkv = h @ qkv_w.T
qkv = qkv.reshape(1, 784, HEADS, 3 * HDIM)
q = qkv[:, :, :, :HDIM]
k = qkv[:, :, :, HDIM:2*HDIM]
v = qkv[:, :, :, 2*HDIM:3*HDIM]

# QK norm
q = F.rms_norm(q, [128], weight=q_norm_w, eps=1e-6)
k = F.rms_norm(k, [128], weight=k_norm_w, eps=1e-6)

print(f"\nAfter QKV+QKNorm:")
print(f"  Q range: [{q.min().item():.4f}, {q.max().item():.4f}]")
print(f"  Q first 10: {q[0, 0, 0, :10].numpy()}")

# Save for comparison
np.save("C:/Users/eman5/WuBuMM/build/ref_patch_proj.npy", x)
np.save("C:/Users/eman5/WuBuMM/build/ref_after_modulate.npy", h.numpy())
np.save("C:/Users/eman5/WuBuMM/build/ref_q.npy", q.numpy())

# Now load C intermediate values
# The C code saves the final output, but we need intermediate values
# For now, just compare patch_proj
print(f"\n--- Comparison ---")

# Load C's after-patch-proj (from the debug output)
# C's After patch_proj: first 100 vals range=[-13.0970, 5.8106]
# PyTorch's After patch_proj: range=[-34.1894, 32.0059]
# These don't match! The C code doesn't add bias!

print(f"C patch_proj range: [-13.0970, 5.8106]")
print(f"PyTorch patch_proj range: [{x.min():.4f}, {x.max():.4f}]")
print(f"\nNOTE: C code may not add bias, or uses different weight layout")
