import struct, numpy as np
import torch

def load_bin(path):
    with open(path, 'rb') as f:
        dims = struct.unpack('ii', f.read(8))
        return np.frombuffer(f.read(), dtype=np.float32).reshape(dims[0], dims[1])

def cos_sim(a, b):
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    return float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-12))

import safetensors.torch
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

# Post quant conv + x_embedder
pq_w = w["post_quant_conv.weight"].reshape(24, 24)
pq_b = w["post_quant_conv.bias"]
hidden = torch.nn.functional.linear(latents, pq_w, pq_b)
hidden = torch.nn.functional.linear(hidden, w["decoder.x_embedder.weight"], w["decoder.x_embedder.bias"])
hidden = hidden.reshape(1, seq_lat, HIDDEN)
reg = w["decoder.register_tokens"]
cls_tok = torch.zeros((1, 1, HIDDEN))
hidden = torch.cat([hidden, reg, cls_tok], dim=1)
seq_full = hidden.shape[1]

# Block 0
p = "decoder.transformer_blocks.0."
x_norm = torch.nn.functional.rms_norm(hidden, (HIDDEN,), w[f"{p}norm1.weight"], eps=1e-5)
qkv = torch.nn.functional.linear(x_norm, w[f"{p}attn.to_qkv.weight"], w[f"{p}attn.to_qkv.bias"])

# Deinterleave Q, K, V (same as C code)
qkv_reshaped = qkv.reshape(1, seq_full, HEADS, 3, HEAD_DIM)
q_raw, k_raw, v_raw = qkv_reshaped.unbind(dim=3)

# Q before QK norm and RoPE
q_before_norm = q_raw.reshape(seq_full, HEADS * HEAD_DIM).numpy()
k_before_norm = k_raw.reshape(seq_full, HEADS * HEAD_DIM).numpy()

# After QK norm (no weight, eps=1e-5)
q_after_norm = (q_raw / torch.sqrt((q_raw*q_raw).mean(dim=-1, keepdim=True) + 1e-5))
k_after_norm = (k_raw / torch.sqrt((k_raw*k_raw).mean(dim=-1, keepdim=True) + 1e-5))
q_after_norm_flat = q_after_norm.reshape(seq_full, HEADS * HEAD_DIM).numpy()
k_after_norm_flat = k_after_norm.reshape(seq_full, HEADS * HEAD_DIM).numpy()

# Load C Q and K after RoPE
c_q_rope = load_bin("build/dbg_q_rope.bin")
c_k_rope = load_bin("build/dbg_k_rope.bin")

print("=== Comparison at each stage ===")
print(f"Q after norm vs C Q after RoPE: cos={cos_sim(q_after_norm_flat, c_q_rope):.10f}")
print(f"K after norm vs C K after RoPE: cos={cos_sim(k_after_norm_flat, c_k_rope):.10f}")

print(f"\nQ after norm: range=[{q_after_norm_flat.min():.4f}, {q_after_norm_flat.max():.4f}], std={q_after_norm_flat.std():.4f}")
print(f"C Q after RoPE: range=[{c_q_rope.min():.4f}, {c_q_rope.max():.4f}], std={c_q_rope.std():.4f}")
print(f"K after norm: range=[{k_after_norm_flat.min():.4f}, {k_after_norm_flat.max():.4f}], std={k_after_norm_flat.std():.4f}")
print(f"C K after RoPE: range=[{c_k_rope.min():.4f}, {c_k_rope.max():.4f}], std={c_k_rope.std():.4f}")

# Check if QK norm makes each head have unit RMS
q_norms = torch.sqrt((q_raw*q_raw).mean(dim=-1))
print(f"\nQ norms before QK norm: mean={q_norms.mean():.4f}, std={q_norms.std():.4f}")
q_after_norms = torch.sqrt((q_after_norm*q_after_norm).mean(dim=-1))
print(f"Q norms after QK norm: mean={q_after_norms.mean():.4f}, std={q_after_norms.std():.4f}")
print(f"Expected Q norm after QK norm: {64**0.5:.4f}")

# Save torch Q after norm for comparison
np.save("build/torch_q_after_norm.npy", q_after_norm_flat)
np.save("build/torch_k_after_norm.npy", k_after_norm_flat)
