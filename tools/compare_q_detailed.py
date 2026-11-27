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

# Load C debug dumps
c_q_before = load_bin("build/dbg_q_before_rope.bin")  # After deinterleave, before QK norm
c_q_after = load_bin("build/dbg_q_rope.bin")  # After QK norm + RoPE

# Compute torch Q before QK norm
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

# Q before QK norm: [seq, HEADS*HEAD_DIM]
q_before_norm = q_raw.reshape(seq_full, HEADS * HEAD_DIM).numpy()

# After QK norm
q_after_norm = (q_raw / torch.sqrt((q_raw*q_raw).mean(dim=-1, keepdim=True) + 1e-5))
q_after_norm_flat = q_after_norm.reshape(seq_full, HEADS * HEAD_DIM).numpy()

print("=== Detailed Q Comparison ===")
print(f"C Q before RoPE vs Torch Q before norm: cos={cos_sim(c_q_before, q_before_norm):.10f}")
print(f"C Q before RoPE vs Torch Q after norm: cos={cos_sim(c_q_before, q_after_norm_flat):.10f}")
print(f"C Q after RoPE vs Torch Q after norm: cos={cos_sim(c_q_after, q_after_norm_flat):.10f}")
print()
print(f"C Q before RoPE: std={c_q_before.std():.6f}")
print(f"Torch Q before norm: std={q_before_norm.std():.6f}")
print(f"Torch Q after norm: std={q_after_norm_flat.std():.6f}")
print(f"C Q after RoPE: std={c_q_after.std():.6f}")

# Check: C Q before RoPE should match Torch Q before norm (both are raw QKV output)
# If they don't match, the issue is in the QKV deinterleave

# Check per-head norms
print(f"\nPer-head analysis (token 0):")
for h in range(3):
    c_head = c_q_before[0, h*64:(h+1)*64]
    t_head = q_before_norm[0, h*64:(h+1)*64]
    cos_h = float(np.dot(c_head, t_head) / (np.linalg.norm(c_head) * np.linalg.norm(t_head) + 1e-12))
    print(f"  Head {h}: C norm={np.linalg.norm(c_head):.4f}, Torch norm={np.linalg.norm(t_head):.4f}, cos={cos_h:.6f}")
