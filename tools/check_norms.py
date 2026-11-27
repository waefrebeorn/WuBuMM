import torch
import numpy as np
import safetensors.torch
import struct

def load_bin(path):
    with open(path, 'rb') as f:
        dims = struct.unpack('ii', f.read(8))
        return np.frombuffer(f.read(), dtype=np.float32).reshape(dims[0], dims[1])

w = safetensors.torch.load_file("D:/code/Wan2GP/ckpts/MiniMax-H3-video_vae_fp16.safetensors")
w = {k: v.float() for k, v in w.items()}

with open("build/h3_dit_for_vae.bin", 'rb') as f:
    dims = struct.unpack('ii', f.read(8))
    latents_np = np.frombuffer(f.read(), dtype=np.float32).reshape(dims[0], dims[1])
latents = torch.from_numpy(latents_np.copy())
seq_lat, latent_ch = latents.shape

HIDDEN = 2048
HEADS = 32
HEAD_DIM = 64

pq_w = w["post_quant_conv.weight"].reshape(24, 24)
pq_b = w["post_quant_conv.bias"]
hidden = torch.nn.functional.linear(latents, pq_w, pq_b)
hidden = torch.nn.functional.linear(hidden, w["decoder.x_embedder.weight"], w["decoder.x_embedder.bias"])
hidden = hidden.reshape(1, seq_lat, HIDDEN)
reg = w["decoder.register_tokens"]
cls_tok = torch.zeros((1, 1, HIDDEN))
hidden = torch.cat([hidden, reg, cls_tok], dim=1)
seq_full = hidden.shape[1]

p = "decoder.transformer_blocks.0."
x_norm = torch.nn.functional.rms_norm(hidden, (HIDDEN,), w[f"{p}norm1.weight"], eps=1e-5)
qkv = torch.nn.functional.linear(x_norm, w[f"{p}attn.to_qkv.weight"], w[f"{p}attn.to_qkv.bias"])
qkv_reshaped = qkv.reshape(1, seq_full, HEADS, 3, HEAD_DIM)
q_raw, k_raw, v_raw = qkv_reshaped.unbind(dim=3)

# Check: does torch rms_norm with eps=1e-5 produce the same result as the C code?
# Torch: q / sqrt(mean(q^2) + eps)
# C code: q / sqrt(mean(q^2) + 1e-5f)

# QK norm in torch
q_after_norm = (q_raw / torch.sqrt((q_raw*q_raw).mean(dim=-1, keepdim=True) + 1e-5))

# Check RMS per head (should be 1.0)
rms_after = torch.sqrt((q_after_norm * q_after_norm).mean(dim=-1))
print(f"RMS after QK norm (token 0):")
print(f"  Mean: {rms_after[0, 0, :].mean():.6f}")
print(f"  Std: {rms_after[0, 0, :].std():.6f}")
print(f"  Min: {rms_after[0, 0, :].min():.6f}")
print(f"  Max: {rms_after[0, 0, :].max():.6f}")
print(f"  First 5: {rms_after[0, 0, :5].tolist()}")

# Check norms per head (should be sqrt(64) = 8.0 if RMS=1.0)
norms_after = torch.sqrt((q_after_norm * q_after_norm).sum(dim=-1))
print(f"\nNorms after QK norm (token 0):")
print(f"  Mean: {norms_after[0, 0, :].mean():.6f}")
print(f"  Std: {norms_after[0, 0, :].std():.6f}")
print(f"  First 5: {norms_after[0, 0, :5].tolist()}")

# Now apply RoPE and check norms again
ROPE_DIM = 48
t, h, w_dim = 7, 16, 28
grids = [2.0 * (torch.arange(0.5, s) / s) - 1.0 for s in (t, h, w_dim)]
pos_ids = torch.stack(torch.meshgrid(*grids, indexing="ij"), dim=-1).reshape(-1, 3).unsqueeze(0)
suffix = torch.zeros((1, 5, 3))
pos_ids = torch.cat([pos_ids, suffix], dim=1)

inv_freq = 1.0 / (100.0 ** torch.arange(0, 1, 2*3/ROPE_DIM, dtype=torch.float32))
angles = 2.0 * np.pi * pos_ids.unsqueeze(-1) * inv_freq.reshape(1,1,1,-1)
angles = angles.flatten(2, 3).tile(2).unsqueeze(2)
cos_emb = angles.cos()
sin_emb = angles.sin()

q_rot = q_after_norm[..., :ROPE_DIM]
q_first, q_second = q_rot.chunk(2, dim=-1)
half = ROPE_DIM // 2
cos_first = cos_emb[..., :half]
cos_second = cos_emb[..., half:]
sin_first = sin_emb[..., :half]
sin_second = sin_emb[..., half:]
q_after_norm[..., :half] = q_first * cos_first - q_second * sin_first
q_after_norm[..., half:ROPE_DIM] = q_second * cos_second + q_first * sin_second

norms_after_rope = torch.sqrt((q_after_norm * q_after_norm).sum(dim=-1))
print(f"\nNorms after RoPE (token 0):")
print(f"  Mean: {norms_after_rope[0, 0, :].mean():.6f}")
print(f"  Std: {norms_after_rope[0, 0, :].std():.6f}")
print(f"  First 5: {norms_after_rope[0, 0, :5].tolist()}")
