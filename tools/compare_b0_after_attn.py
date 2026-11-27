import struct, numpy as np
import torch
import safetensors.torch

def load_bin(path):
    with open(path, 'rb') as f:
        dims = struct.unpack('ii', f.read(8))
        return np.frombuffer(f.read(), dtype=np.float32).reshape(dims[0], dims[1])

def cos_sim(a, b):
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    return float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-12))

# Load C block 0 output
c_b0 = load_bin("build/h_block_0_c.bin")

# Compute torch block 0 output (up to after residual, before norm2)
device = "cpu"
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
ROPE_DIM = 48

pq_w = w["post_quant_conv.weight"].reshape(24, 24)
pq_b = w["post_quant_conv.bias"]
hidden = torch.nn.functional.linear(latents, pq_w, pq_b)
hidden = torch.nn.functional.linear(hidden, w["decoder.x_embedder.weight"], w["decoder.x_embedder.bias"])
hidden = hidden.reshape(1, seq_lat, HIDDEN)
reg = w["decoder.register_tokens"]
cls_tok = torch.zeros((1, 1, HIDDEN))
hidden_orig = hidden.clone()  # Save for residual
hidden = torch.cat([hidden, reg, cls_tok], dim=1)
seq_full = hidden.shape[1]

p = "decoder.transformer_blocks.0."
x_norm = torch.nn.functional.rms_norm(hidden, (HIDDEN,), w[f"{p}norm1.weight"], eps=1e-5)
qkv = torch.nn.functional.linear(x_norm, w[f"{p}attn.to_qkv.weight"], w[f"{p}attn.to_qkv.bias"])
qkv_reshaped = qkv.reshape(1, seq_full, HEADS, 3, HEAD_DIM)
q_raw, k_raw, v_raw = qkv_reshaped.unbind(dim=3)

q = q_raw / torch.sqrt((q_raw*q_raw).mean(dim=-1, keepdim=True) + 1e-5)
k = k_raw / torch.sqrt((k_raw*k_raw).mean(dim=-1, keepdim=True) + 1e-5)
v_tensor = v_raw

# RoPE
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

q_rot = q[..., :ROPE_DIM]
k_rot = k[..., :ROPE_DIM]
q_first, q_second = q_rot.chunk(2, dim=-1)
k_first, k_second = k_rot.chunk(2, dim=-1)
half = ROPE_DIM // 2

q_first_out = q_first * cos_emb[..., :half] - q_second * sin_emb[..., :half]
q_second_out = q_second * cos_emb[..., half:] + q_first * sin_emb[..., half:]
k_first_out = k_first * cos_emb[..., :half] - k_second * sin_emb[..., :half]
k_second_out = k_second * cos_emb[..., half:] + k_first * sin_emb[..., half:]
q[..., :half].copy_(q_first_out)
q[..., half:ROPE_DIM].copy_(q_second_out)
k[..., :half].copy_(k_first_out)
k[..., half:ROPE_DIM].copy_(k_second_out)

# Attention
q_t = q.transpose(1, 2)
k_t = k.transpose(1, 2)
v_t = v_tensor.transpose(1, 2)
scale = 1.0 / np.sqrt(HEAD_DIM)
scores = torch.matmul(q_t, k_t.transpose(-2, -1)) * scale
attn_w = torch.nn.functional.softmax(scores, dim=-1)
attn_out = torch.matmul(attn_w, v_t)
attn_out = attn_out.transpose(1, 2).reshape(1, seq_full, HIDDEN)

# Output projection
attn_out = torch.nn.functional.linear(attn_out, w[f"{p}attn.to_out.weight"], w[f"{p}attn.to_out.bias"])

# Scale1 + residual
attn_out = attn_out * w[f"{p}scale1"].view(1, 1, -1)
hidden = hidden + attn_out

# Compare at this stage (after output proj + scale1 + residual, before norm2)
torch_b0_after_attn = hidden[:, :seq_lat, :].reshape(seq_lat, HIDDEN).numpy()

print(f"C block0 vs Torch block0 (after attn+outproj+scale1+residual): cos={cos_sim(c_b0[:seq_lat], torch_b0_after_attn):.10f}")
print(f"Max abs diff: {np.max(np.abs(c_b0[:seq_lat] - torch_b0_after_attn)):.10f}")
print(f"C: range=[{c_b0[:seq_lat].min():.6f}, {c_b0[:seq_lat].max():.6f}], std={c_b0[:seq_lat].std():.6f}")
print(f"Torch: range=[{torch_b0_after_attn.min():.6f}, {torch_b0_after_attn.max():.6f}], std={torch_b0_after_attn.std():.6f}")
