#!/usr/bin/env python3
"""Apply condition_proj + token_refiner to ClipProj embeddings using PyTorch"""
import sys, os, json, struct
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Load H3 config
print("=== H3 condition_proj + token_refiner ===")

# Load ClipProj embeddings [seq, 5120]
with open(r'C:\Users\eman5\WuBuMM\build\qwen3vl_4b_proj_embeds.f32', 'rb') as f:
    seq, hidden = np.frombuffer(f.read(8), dtype=np.int32)
    embeds = np.frombuffer(f.read(), dtype=np.float32).reshape(seq, hidden)
print(f"Input: {embeds.shape}")
embeds_t = torch.from_numpy(embeds).unsqueeze(0)  # [1, seq, 5120]

# Load condition_proj weights from H3 checkpoint
h3_path = r'D:\code\Wan2GP\ckpts\MiniMax-H3-FL2VA-pruned_rank8_int8_convrot.safetensors'
print(f"Loading H3 weights from {h3_path}...")

with open(h3_path, 'rb') as f:
    hs = struct.unpack('<Q', f.read(8))[0]
    header = json.loads(f.read(hs))
    data_start = 8 + hs

def load_h3_tensor(name):
    info = header[name]
    start, end = info['data_offsets']
    with open(h3_path, 'rb') as f:
        f.seek(data_start + start)
        data = f.read(end - start)
    dtype = info['dtype']
    shape = info['shape']
    if dtype == 'BF16':
        arr = np.frombuffer(data, dtype=np.uint16)
        # BF16 to FP32: shift left 16 bits
        arr = (arr.astype(np.uint32) << 16).view(np.float32)
    elif dtype == 'F32':
        arr = np.frombuffer(data, dtype=np.float32)
    else:
        raise ValueError(f"Unknown dtype: {dtype}")
    return torch.from_numpy(arr.reshape(shape))

# Load condition_proj
print("Loading condition_proj...")
cp_w = load_h3_tensor('condition_proj.weight')  # [5376, 5120]
cp_b = load_h3_tensor('condition_proj.bias')    # [5376]
print(f"  W: {cp_w.shape}, b: {cp_b.shape}")

# Apply condition_proj
hidden_states = F.linear(embeds_t.squeeze(0), cp_w, cp_b)  # [seq, 5376]
print(f"After condition_proj: {hidden_states.shape}")

# Token refiner blocks
H3_HIDDEN = 5376
H3_ATTN_DIM = 7168
H3_NUM_HEADS = 56
H3_HEAD_DIM = 128
H3_FF_DIM = 14336
H3_KV_HEADS = 8  # Not used in token_refiner (uses MHA)

for block_idx in range(2):
    print(f"Loading token_refiner block {block_idx}...")
    norm1_w = load_h3_tensor(f'token_refiner.blocks.{block_idx}.norm1.weight')
    norm2_w = load_h3_tensor(f'token_refiner.blocks.{block_idx}.norm2.weight')
    qkv_w = load_h3_tensor(f'token_refiner.blocks.{block_idx}.attn.qkv_proj.weight')
    qn_w = load_h3_tensor(f'token_refiner.blocks.{block_idx}.attn.q_norm.weight')
    kn_w = load_h3_tensor(f'token_refiner.blocks.{block_idx}.attn.k_norm.weight')
    o_w = load_h3_tensor(f'token_refiner.blocks.{block_idx}.attn.out_proj.weight')
    fc1_w = load_h3_tensor(f'token_refiner.blocks.{block_idx}.mlp.fc1.weight')
    fc2_w = load_h3_tensor(f'token_refiner.blocks.{block_idx}.mlp.fc2.weight')

    # RMSNorm 1
    var = hidden_states.pow(2).mean(-1, keepdim=True) + 1e-6
    hidden_states = hidden_states * torch.rsqrt(var) * norm1_w

    # QKV projection
    qkv = F.linear(hidden_states, qkv_w)  # [seq, 21504]
    q = qkv[:, :H3_ATTN_DIM]
    k = qkv[:, H3_ATTN_DIM:H3_ATTN_DIM*2]
    v = qkv[:, H3_ATTN_DIM*2:]

    # Token refiner uses MHA (not GQA) with 56 heads
    # qkv_proj: [21504, 5376] → Q, K, V each [7168] = 56 heads × 128 dim
    q = qkv[:, :H3_ATTN_DIM].reshape(seq, H3_NUM_HEADS, H3_HEAD_DIM).permute(1, 0, 2)
    k = qkv[:, H3_ATTN_DIM:H3_ATTN_DIM*2].reshape(seq, H3_NUM_HEADS, H3_HEAD_DIM).permute(1, 0, 2)
    v = qkv[:, H3_ATTN_DIM*2:].reshape(seq, H3_NUM_HEADS, H3_HEAD_DIM).permute(1, 0, 2)

    # QK norm
    var_q = q.pow(2).mean(-1, keepdim=True) + 1e-5
    q = q * torch.rsqrt(var_q) * qn_w
    var_k = k.pow(2).mean(-1, keepdim=True) + 1e-5
    k = k * torch.rsqrt(var_k) * kn_w

    # Attention
    attn_weights = torch.matmul(q, k.transpose(-2, -1)) / (H3_HEAD_DIM ** 0.5)
    # Causal mask
    mask = torch.triu(torch.ones(seq, seq, device=attn_weights.device), diagonal=1).bool()
    attn_weights.masked_fill_(mask.unsqueeze(0), float('-inf'))
    attn_weights = F.softmax(attn_weights, dim=-1)
    attn_out = torch.matmul(attn_weights, v)  # [56, seq, 128]

    # Reshape and output proj
    attn_out = attn_out.permute(1, 0, 2).reshape(seq, H3_ATTN_DIM)
    hidden_states = hidden_states + F.linear(attn_out, o_w)

    # RMSNorm 2
    var = hidden_states.pow(2).mean(-1, keepdim=True) + 1e-6
    hidden_states = hidden_states * torch.rsqrt(var) * norm2_w

    # MLP (SwiGLU)
    gate_up = F.linear(hidden_states, fc1_w)
    gate = gate_up[:, :H3_FF_DIM]
    up = gate_up[:, H3_FF_DIM:]
    hidden_states = hidden_states + F.linear(F.silu(gate) * up, fc2_w)

    print(f"  Block {block_idx} done")

# Final norm
print("Loading final_norm...")
fn_w = load_h3_tensor('token_refiner.final_norm.weight')
var = hidden_states.pow(2).mean(-1, keepdim=True) + 1e-6
hidden_states = hidden_states * torch.rsqrt(var) * fn_w

print(f"Output: {hidden_states.shape}")

# Save
outpath = r'C:\Users\eman5\WuBuMM\build\h3_conditioned.f32'
with open(outpath, 'wb') as f:
    hdr = np.array([seq, H3_HIDDEN], dtype=np.int32)
    f.write(hdr.tobytes())
    f.write(hidden_states.detach().numpy().astype(np.float32).tobytes())

print(f"Saved {outpath}")
print(f"Range: {hidden_states.min().item():.4f} to {hidden_states.max().item():.4f}")
