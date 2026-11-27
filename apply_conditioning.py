#!/usr/bin/env python3
"""Apply condition_proj + token_refiner to existing embeddings.
Usage: python apply_conditioning.py <input_emb.f32> <output.f32>
"""
import struct, sys, numpy as np, os
os.chdir('C:/Users/eman5/WuBuMM')

input_file = sys.argv[1] if len(sys.argv) > 1 else 'build/qwen3vl_text_embeds_v5.f32'
output_file = sys.argv[2] if len(sys.argv) > 2 else 'build/text_conditioned_ready.f32'

# Load raw embeddings [text_len, 5120]
with open(input_file, 'rb') as f:
    dims = struct.unpack('ii', f.read(8))
    raw_emb = np.frombuffer(f.read(), dtype=np.float32).reshape(dims)
text_len = dims[0]
print(f"Input: {raw_emb.shape}")

# Load conditioning weights from safetensors
from safetensors.torch import load_file
st_path = 'D:/code/Wan2GP/ckpts/MiniMax-H3-FL2VA-pruned_rank8_int8_convrot.safetensors'
print("Loading safetensors weights...")
sd = load_file(st_path, device='cpu')

H = 5376
IH = 7168
FD = 14336
HEADS = 56
HDIM = 128

# Step 1: condition_proj
print("Applying condition_proj...")
cond_w = sd['condition_proj.weight'].float().numpy()
cond_b = sd['condition_proj.bias'].float().numpy()
x = raw_emb @ cond_w.T + cond_b  # [text_len, H]
print(f"After condition_proj: {x.shape}")

# Step 2: token_refiner
def rmsnorm(x, w):
    return x / np.sqrt(np.mean(x**2, axis=-1, keepdims=True) + 1e-5) * (1.0 + w)

def rmsnorm_nw(x):
    return x / np.sqrt(np.mean(x**2, axis=-1, keepdims=True) + 1e-5)

for layer in range(2):
    prefix = f'token_refiner.blocks.{layer}'
    n1 = sd[f'{prefix}.norm1.weight'].float().numpy()
    n2 = sd[f'{prefix}.norm2.weight'].float().numpy()
    qkv_w = sd[f'{prefix}.attn.qkv_proj.weight'].float().numpy()
    out_w = sd[f'{prefix}.attn.out_proj.weight'].float().numpy()
    qn_w = sd[f'{prefix}.attn.q_norm.weight'].float().numpy()
    kn_w = sd[f'{prefix}.attn.k_norm.weight'].float().numpy()
    fc1_w = sd[f'{prefix}.mlp.fc1.weight'].float().numpy()
    fc2_w = sd[f'{prefix}.mlp.fc2.weight'].float().numpy()
    
    # Self-attention
    h_norm = rmsnorm_nw(x)
    qkv = h_norm @ qkv_w.T
    q = qkv[:, :IH].reshape(text_len, HEADS, HDIM)
    k = qkv[:, IH:2*IH].reshape(text_len, HEADS, HDIM)
    v = qkv[:, 2*IH:].reshape(text_len, HEADS, HDIM)
    
    q = rmsnorm(q, qn_w)
    k = rmsnorm(k, kn_w)
    
    scale = 1.0 / np.sqrt(HDIM)
    attn_out = np.zeros((text_len, HEADS, HDIM), dtype=np.float32)
    for h in range(HEADS):
        scores = q[:, h] @ k[:, h].T * scale
        mask = np.triu(np.ones((text_len, text_len), dtype=np.float32), k=1) * -1e9
        scores = scores + mask
        scores = scores - scores.max(axis=-1, keepdims=True)
        exp_s = np.exp(scores)
        weights = exp_s / exp_s.sum(axis=-1, keepdims=True)
        attn_out[:, h] = weights @ v[:, h]
    
    attn_out = attn_out.reshape(text_len, IH) @ out_w.T
    x = x + attn_out
    
    # FFN (SwiGLU)
    h2 = rmsnorm_nw(x)
    fc1 = h2 @ fc1_w.T
    gate = 1.0 / (1.0 + np.exp(-fc1[:, :FD]))
    ff_out = (gate * fc1[:, FD:]) @ fc2_w.T
    x = x + ff_out
    print(f"  Layer {layer} done")

# Final norm
fn = sd['token_refiner.final_norm.weight'].float().numpy()
x = rmsnorm_nw(x)

print(f"Final: {x.shape}, range=[{x.min():.2f}, {x.max():.2f}]")

# Save
with open(output_file, 'wb') as f:
    f.write(struct.pack('ii', x.shape[0], x.shape[1]))
    f.write(x.astype(np.float32).tobytes())
print(f"Saved: {output_file}")
