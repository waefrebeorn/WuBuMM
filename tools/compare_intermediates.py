import struct, numpy as np
import torch
import os

os.environ['PYTHONPATH'] = ''

def load_bin(path):
    with open(path, 'rb') as f:
        dims = struct.unpack('ii', f.read(8))
        return np.frombuffer(f.read(), dtype=np.float32).reshape(dims[0], dims[1])

def cos_sim(a, b):
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    return float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-12))

# Load C debug dumps
c_q = load_bin('build/dbg_q_rope.bin')  # [3141, 2048]
c_k = load_bin('build/dbg_k_rope.bin')
c_v = load_bin('build/dbg_v.bin')
c_attn = load_bin('build/dbg_attn_out.bin')

print(f"C Q shape: {c_q.shape}, range=[{c_q.min():.6f}, {c_q.max():.6f}]")
print(f"C K shape: {c_k.shape}, range=[{c_k.min():.6f}, {c_k.max():.6f}]")
print(f"C V shape: {c_v.shape}, range=[{c_v.min():.6f}, {c_v.max():.6f}]")
print(f"C attn shape: {c_attn.shape}, range=[{c_attn.min():.6f}, {c_attn.max():.6f}]")

# Now compute the same intermediates with torch
import safetensors.torch
w = safetensors.torch.load_file("D:/code/Wan2GP/ckpts/MiniMax-H3-video_vae_fp16.safetensors")
device = "cpu"  # Use CPU for easier comparison
w = {k: v.float() for k, v in w.items()}

# Load latents
with open("build/h3_dit_for_vae.bin", 'rb') as f:
    dims = struct.unpack('ii', f.read(8))
    latents_np = np.frombuffer(f.read(), dtype=np.float32).reshape(dims[0], dims[1])
latents = torch.from_numpy(latents_np.copy())
seq_lat, latent_ch = latents.shape

HIDDEN = 2048
HEADS = 32
HEAD_DIM = 64
ROPE_DIM = 48

# Post quant conv
pq_w = w["post_quant_conv.weight"].reshape(24, 24)
pq_b = w["post_quant_conv.bias"]
hidden = torch.nn.functional.linear(latents, pq_w, pq_b)

# x_embedder
hidden = torch.nn.functional.linear(hidden, w["decoder.x_embedder.weight"], w["decoder.x_embedder.bias"])
hidden = hidden.reshape(1, seq_lat, HIDDEN)

# Append register + cls tokens
reg = w["decoder.register_tokens"]
cls_tok = torch.zeros((1, 1, HIDDEN))
hidden = torch.cat([hidden, reg, cls_tok], dim=1)
seq_full = hidden.shape[1]

# Block 0
p = "decoder.transformer_blocks.0."

# norm1
x_norm = torch.nn.functional.rms_norm(hidden, (HIDDEN,), w[f"{p}norm1.weight"], eps=1e-5)

# QKV
qkv = torch.nn.functional.linear(x_norm, w[f"{p}attn.to_qkv.weight"], w[f"{p}attn.to_qkv.bias"])
qkv = qkv.reshape(1, seq_full, HEADS, 3, HEAD_DIM)
q, k, v = qkv.unbind(dim=3)

# QK norm
q = q / torch.sqrt((q*q).mean(dim=-1, keepdim=True) + 1e-5)
k = k / torch.sqrt((k*k).mean(dim=-1, keepdim=True) + 1e-5)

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
cos_first = cos_emb[..., :half]
cos_second = cos_emb[..., half:]
sin_first = sin_emb[..., :half]
sin_second = sin_emb[..., half:]
q[..., :half] = q_first * cos_first - q_second * sin_first
q[..., half:ROPE_DIM] = q_second * cos_second + q_first * sin_second
k[..., :half] = k_first * cos_first - k_second * sin_first
k[..., half:ROPE_DIM] = k_second * cos_second + k_first * sin_second

# Convert to [seq, HEADS*HEAD_DIM] layout (matching C code)
# Torch: [1, seq, HEADS, HEAD_DIM] -> [seq, HEADS*HEAD_DIM]
q_torch = q.reshape(seq_full, HEADS * HEAD_DIM).numpy()
k_torch = k.reshape(seq_full, HEADS * HEAD_DIM).numpy()
v_torch = v.reshape(seq_full, HEADS * HEAD_DIM).numpy()

print(f"\nTorch Q shape: {q_torch.shape}, range=[{q_torch.min():.6f}, {q_torch.max():.6f}]")
print(f"Torch K shape: {k_torch.shape}, range=[{k_torch.min():.6f}, {k_torch.max():.6f}]")
print(f"Torch V shape: {v_torch.shape}, range=[{v_torch.min():.6f}, {v_torch.max():.6f}]")

# Compare
print(f"\nQ cosine: {cos_sim(c_q, q_torch):.10f}")
print(f"K cosine: {cos_sim(c_k, k_torch):.10f}")
print(f"V cosine: {cos_sim(c_v, v_torch):.10f}")

print(f"Q max diff: {np.max(np.abs(c_q - q_torch)):.10f}")
print(f"K max diff: {np.max(np.abs(c_k - k_torch)):.10f}")
print(f"V max diff: {np.max(np.abs(c_v - v_torch)):.10f}")

# Save torch Q, K, V for further comparison
np.save("build/torch_q_rope.npy", q_torch)
np.save("build/torch_k_rope.npy", k_torch)
np.save("build/torch_v.npy", v_torch)
