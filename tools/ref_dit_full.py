import numpy as np
from safetensors.torch import load_file

# Load C latent
c_latent = np.fromfile("C:/Users/eman5/WuBuMM/build/c_latent.bin", dtype=np.float32)

# Patchify
NUM_PATCHES = 784
VIDEO_CH = 96
c_patches = np.zeros((NUM_PATCHES, VIDEO_CH), dtype=np.float32)
pidx = 0
for t in range(7):
    for h in range(0, 16, 2):
        for w in range(0, 28, 2):
            idx = 0
            for c in range(24):
                for dh in range(2):
                    for dw in range(2):
                        c_patches[pidx, idx] = c_latent[(c * 7 + t) * 16 * 28 + (h+dh) * 28 + (w+dw)]
                        idx += 1
            pidx += 1

# Load weight and bias
sd = load_file("D:/code/Wan2GP/ckpts/MiniMax-H3-Turbo-MERGED.safetensors")
W_pp = sd["video_patch_proj.weight"].float().numpy()
b_pp = sd["video_patch_proj.bias"].float().numpy()

# Full patch projection with bias
x = c_patches @ W_pp.T + b_pp
print(f"Python patch_proj (with bias): range=[{x.min():.4f}, {x.max():.4f}]")
print(f"Python patch_proj[0..9]: {x[0, :10]}")

# The C code's "After patch_proj" debug shows WITHOUT bias
# But the actual input to the block includes the bias
# So the C block input should match Python's x

# Now run the full block
H = 5376
IH = 7168
FD = 14336
HEADS = 56
HDIM = 128

norm1_w = sd["blocks.0.norm1.weight"].float().numpy()
norm2_w = sd["blocks.0.norm2.weight"].float().numpy()

# Dequantize weights
qkv_raw = sd["blocks.0.attn.qkv_proj.weight"]
qkv_scale = sd["blocks.0.attn.qkv_proj.weight_scale"].float().numpy()
qkv_deq = qkv_raw.float().numpy() * qkv_scale

out_raw = sd["blocks.0.attn.out_proj.weight"]
out_scale = sd["blocks.0.attn.out_proj.weight_scale"].float().numpy()
out_deq = out_raw.float().numpy() * out_scale

fc1_raw = sd["blocks.0.mlp.fc1.weight"]
fc1_scale = sd["blocks.0.mlp.fc1.weight_scale"].float().numpy()
fc1_deq = fc1_raw.float().numpy() * fc1_scale

fc2_raw = sd["blocks.0.mlp.fc2.weight"]
fc2_scale = sd["blocks.0.mlp.fc2.weight_scale"].float().numpy()
fc2_deq = fc2_raw.float().numpy() * fc2_scale

# AdaLN
adaln_w = sd["blocks.0.adaln_proj.linear.weight"].float().numpy()
adaln_b = sd["blocks.0.adaln_proj.linear.bias"].float().numpy()
temb = np.zeros(8, dtype=np.float32)
adaln_out = adaln_w @ temb + adaln_b

shift_msa = adaln_out[0:H]
scale_msa = adaln_out[H:2*H]
gate_msa = adaln_out[2*H:3*H]
shift_mlp = adaln_out[3*H:4*H]
scale_mlp = adaln_out[4*H:5*H]
gate_mlp = adaln_out[5*H:6*H]

# RoPE
inv_freq = 1.0 / (10000.0 ** (np.arange(0, 32, 2, dtype=np.float32) / 32))
positions = []
for t in range(7):
    for h in range(8):
        for w in range(14):
            positions.append([t, h, w])
positions = np.array(positions, dtype=np.float32)

angles = np.zeros((NUM_PATCHES, 48), dtype=np.float32)
for ax in range(3):
    for f in range(16):
        angles[:, ax*16 + f] = positions[:, ax] * inv_freq[f]

cos_sin = np.zeros((NUM_PATCHES, 96), dtype=np.float32)
cos_sin[:, :48] = np.cos(angles)
cos_sin[:, 48:] = np.sin(angles)

def rmsnorm(x, weight):
    ss = np.sum(x**2, axis=-1, keepdims=True) / x.shape[-1]
    return x / np.sqrt(ss + 1e-5) * weight

def rmsnorm_heads(x):
    ss = np.sum(x**2, axis=-1, keepdims=True) / x.shape[-1]
    return x / np.sqrt(ss + 1e-5)

# Step 1: RMSNorm
normed = rmsnorm(x, norm1_w)
print(f"\nPython RMSNorm: range=[{normed.min():.4f}, {normed.max():.4f}]")
print(f"C code RMSNorm: range=[-4.4224, 2.0905]")

# AdaLN modulate
modulated = normed * (1 + scale_msa[None, :]) + shift_msa[None, :]
print(f"\nPython AdaLN modulate: range=[{modulated.min():.4f}, {modulated.max():.4f}]")
print(f"C code AdaLN modulate: range=[-0.4847, 0.8093]")

# QKV
qkv = modulated @ qkv_deq.T
qkv = qkv.reshape(NUM_PATCHES, 3, HEADS, HDIM)
q = qkv[:, 0, :, :]
k = qkv[:, 1, :, :]
v = qkv[:, 2, :, :]
print(f"\nPython Q: range=[{q.min():.4f}, {q.max():.4f}]")

# QK norm
q = rmsnorm_heads(q)
k = rmsnorm_heads(k)

# RoPE
ROPE_DIM = 48
half = ROPE_DIM // 2
cos = cos_sin[:, :ROPE_DIM][:, None, :]
sin = cos_sin[:, ROPE_DIM:][:, None, :]

q_rope = q[:, :, :ROPE_DIM].copy()
k_rope = k[:, :, :ROPE_DIM].copy()

for d in range(half):
    cos_d = cos[:, :, d]
    sin_d = sin[:, :, d]
    q_d = q_rope[:, :, d]
    q_dh = q_rope[:, :, d + half]
    k_d = k_rope[:, :, d]
    k_dh = k_rope[:, :, d + half]
    
    q_rope[:, :, d] = q_d * cos_d - q_dh * sin_d
    q_rope[:, :, d + half] = q_dh * cos_d + q_d * sin_d
    k_rope[:, :, d] = k_d * cos_d - k_dh * sin_d
    k_rope[:, :, d + half] = k_dh * cos_d + k_d * sin_d

q[:, :, :ROPE_DIM] = q_rope
k[:, :, :ROPE_DIM] = k_rope
print(f"Python After RoPE: Q range=[{q.min():.4f}, {q.max():.4f}]")

# Attention
scale = 1.0 / np.sqrt(HDIM)
attn_out = np.zeros((NUM_PATCHES, HEADS, HDIM), dtype=np.float32)
for h in range(HEADS):
    q_h = q[:, h, :]
    k_h = k[:, h, :]
    v_h = v[:, h, :]
    scores = q_h @ k_h.T * scale
    scores = scores - np.max(scores, axis=-1, keepdims=True)
    scores = np.exp(scores)
    scores = scores / np.sum(scores, axis=-1, keepdims=True)
    attn_out[:, h, :] = scores @ v_h

print(f"Python After attention: range=[{attn_out.min():.4f}, {attn_out.max():.4f}]")
print(f"C code After attention: range=[-3.3450, 4.6146]")

# Output projection
attn_flat = attn_out.reshape(NUM_PATCHES, IH)
out = attn_flat @ out_deq.T
print(f"\nPython After out_proj: range=[{out.min():.4f}, {out.max():.4f}]")
print(f"C code After out_proj: range=[-21.3958, 19.7246]")

# Gated residual
x_out = x + gate_msa[None, :] * out
print(f"Python After attn residual: range=[{x_out.min():.4f}, {x_out.max():.4f}]")
print(f"C code After attn residual: range=[-4.7908, 5.4595]")

# MLP branch
normed2 = rmsnorm(x_out, norm2_w)
modulated2 = normed2 * (1 + scale_mlp[None, :]) + shift_mlp[None, :]

gate_val = modulated2 @ fc1_deq[:FD].T
up_val = modulated2 @ fc1_deq[FD:].T

def silu(x):
    return x / (1 + np.exp(-x))

swiglu = silu(gate_val) * up_val
print(f"\nPython After SwiGLU: range=[{swiglu.min():.4f}, {swiglu.max():.4f}]")
print(f"C code After SwiGLU: range=[-6.2158, 10.0586]")

ffn_out = swiglu @ fc2_deq.T
print(f"Python After FFN down: range=[{ffn_out.min():.4f}, {ffn_out.max():.4f}]")
print(f"C code After FFN down: range=[-69.4093, 62.0676]")

x_final = x_out + gate_mlp[None, :] * ffn_out
print(f"\nPython After block: range=[{x_final.min():.4f}, {x_final.max():.4f}]")
print(f"C code After block: range=[-1738.4606, 1597.8123]")

# Save for comparison
np.save("C:/Users/eman5/WuBuMM/build/ref_block0_full.npy", x_final.astype(np.float32))
print("\nSaved ref_block0_full.npy")
