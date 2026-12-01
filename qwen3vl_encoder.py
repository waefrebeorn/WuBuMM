#!/usr/bin/env python3
"""
Qwen3-VL Text Encoder — raw safetensors I/O + NumPy forward pass.
Extracts text embeddings for H3 DiT conditioning.

Architecture: Qwen3-VL 32B (50 layers, GQA 64Q/8KV, head_dim=128, hidden=5120)
Quanto format: INT8 data + BF16 per-row scale

Usage: python qwen3vl_encoder.py <prompt> <output.f32>
"""
import struct, json, sys, os
import numpy as np

# ─── Config (from config.json) ───────────────────────────────────────────────
MODEL_DIR = r"D:\code\Wan2GP\ckpts\Qwen3-VL-32B-Instruct"
SAFETENSOR_FILE = os.path.join(MODEL_DIR, "Qwen3-VL-32B-Instruct-layer50_quanto_bf16_int8.safetensors")
CONFIG_FILE = os.path.join(MODEL_DIR, "config.json")

HIDDEN = 5120
NUM_Q_HEADS = 64
NUM_KV_HEADS = 8
HEAD_DIM = 128
NUM_LAYERS = 50  # trimmed from 64
FF_HID = 25600
ROPE_THETA = 5000000.0
NORM_EPS = 1e-6
QKV_DIM = NUM_Q_HEADS * HEAD_DIM  # 8192
KV_DIM = NUM_KV_HEADS * HEAD_DIM  # 1024

# ─── Helpers ─────────────────────────────────────────────────────────────────
def bf16_to_f32(raw_bytes):
    raw = np.frombuffer(raw_bytes, dtype=np.uint16)
    f32_bits = raw.astype(np.uint32) << 16
    return f32_bits.view(np.float32)

def read_tensor(f, info, data_start):
    offset = data_start + info['data_offsets'][0]
    size = info['data_offsets'][1] - info['data_offsets'][0]
    dtype = info['dtype']
    shape = info['shape']
    f.seek(offset)
    raw = f.read(size)
    if dtype == 'BF16':
        return bf16_to_f32(raw).reshape(shape)
    elif dtype == 'I8':
        return np.frombuffer(raw, dtype=np.int8).reshape(shape)
    elif dtype == 'F32':
        return np.frombuffer(raw, dtype=np.float32).reshape(shape)
    else:
        raise ValueError(f"Unknown dtype: {dtype}")

def rmsnorm(x, weight, eps=NORM_EPS):
    rms = np.sqrt(np.mean(x ** 2, axis=-1, keepdims=True) + eps)
    return x / rms * weight

def rmsnorm_noscale(x, eps=NORM_EPS):
    rms = np.sqrt(np.mean(x ** 2, axis=-1, keepdims=True) + eps)
    return x / rms

def compute_rope(seq_len, rope_dim, theta=ROPE_THETA):
    inv_freq = 1.0 / (theta ** (np.arange(0, rope_dim, 2, dtype=np.float32) / rope_dim))
    t = np.arange(seq_len, dtype=np.float32)
    freqs = np.outer(t, inv_freq)
    return np.cos(freqs), np.sin(freqs)

def apply_rope(qk, cos, sin):
    """Apply RoPE to Q or K. qk: [num_heads, seq_len, head_dim]"""
    dim = cos.shape[-1] * 2
    q1, q2 = qk[..., :dim//2], qk[..., dim//2:dim]
    rot = np.concatenate([q1 * cos - q2 * sin, q2 * cos + q1 * sin], axis=-1)
    if dim < qk.shape[-1]:
        rot = np.concatenate([rot, qk[..., dim:]], axis=-1)
    return rot

def gqa_attention(q, k, v, cos, sin, causal=True):
    """GQA attention.
    q: [Q_HEADS, SEQ, HEAD_DIM]
    k, v: [KV_HEADS, SEQ, HEAD_DIM]
    """
    # Apply RoPE
    q = apply_rope(q, cos, sin)
    k = apply_rope(k, cos, sin)
    
    # QK norm (per-head RMSNorm with weight)
    # Applied in the block, not here
    
    # Expand K,V for GQA (repeat each KV head for Q heads)
    # Q_HEADS=64, KV_HEADS=8, ratio=8
    ratio = NUM_Q_HEADS // NUM_KV_HEADS  # 8
    if ratio > 1:
        # Repeat: [KV_HEADS, SEQ, DIM] -> [Q_HEADS, SEQ, DIM]
        k = np.repeat(k, ratio, axis=0)
        v = np.repeat(v, ratio, axis=0)
    
    # Transpose for matmul: [SEQ, HEADS, DIM]
    q_t = q.transpose(1, 0, 2)  # [S, H, D]
    k_t = k.transpose(1, 0, 2)
    v_t = v.transpose(1, 0, 2)
    
    # Scaled dot-product attention
    scale = 1.0 / np.sqrt(HEAD_DIM)
    scores = np.matmul(q_t, k_t.transpose(0, 2, 1)) * scale  # [S, H, S]
    
    if causal:
        mask = np.triu(np.full_like(scores, -np.inf), k=1)
        scores = scores + mask
    
    # Softmax
    scores_max = np.max(scores, axis=-1, keepdims=True)
    exp_scores = np.exp(scores - scores_max)
    attn_weights = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)
    
    # Attention @ V
    output = np.matmul(attn_weights, v_t)  # [S, H, D]
    
    # Reshape: [S, H, D] -> [S, H*D]
    output = output.reshape(output.shape[0], -1)
    return output

# ─── Main ────────────────────────────────────────────────────────────────────
def main():
    prompt = sys.argv[1] if len(sys.argv) > 1 else "SpongeBob and Donkey Kong"
    output_path = sys.argv[2] if len(sys.argv) > 2 else "build/qwen3vl_text_embeds_v3.f32"
    
    print(f"Prompt: {prompt}")
    
    # Tokenize: C11 by default (no transformers needed), HF when WUBUMM_TOK_BACKEND=hf, both when =check
    print("Tokenizing...")
    from wubu_tokenizer import get_tokenizer
    tokenizer = get_tokenizer()
    token_ids = tokenizer.encode(prompt)
    seq_len = len(token_ids)
    print(f"Tokens: {seq_len}, ids={token_ids}")
    print(f"Tokenizer backend: {type(tokenizer).__name__}")

    # --ids-only stops here. The forward below runs 50 layers of a 32B model in numpy, which is hours of work; the
    # tokenizer seam is fully exercised by the ids alone, so this is the cheap runtime artifact instead of an
    # unaffordable end-to-end run.
    if "--ids-only" in sys.argv:
        print("IDS " + " ".join(str(t) for t in token_ids))
        raise SystemExit(0)
    
    # Open safetensors
    print("Opening safetensors...")
    f = open(SAFETENSOR_FILE, 'rb')
    hs = struct.unpack('<Q', f.read(8))[0]
    header = json.loads(f.read(hs).decode('utf-8'))
    data_start = 8 + hs
    print(f"Data start: {data_start}, {len(header)} tensors in header")
    
    # Load embedding
    print("Loading embedding...")
    emb = read_tensor(f, header['language_model.embed_tokens.weight'], data_start)
    print(f"Embedding: {emb.shape} {emb.dtype}")
    
    # Get hidden states
    hidden = emb[token_ids].astype(np.float32)  # [seq, hidden]
    print(f"Hidden: {hidden.shape}")
    
    # Compute RoPE
    cos, sin = compute_rope(seq_len, HEAD_DIM, ROPE_THETA)
    print(f"RoPE: {cos.shape}")
    
    # Forward through layers
    for layer_idx in range(NUM_LAYERS):
        if layer_idx % 10 == 0:
            print(f"  Layer {layer_idx}/{NUM_LAYERS}...", flush=True)
        
        p = f"language_model.layers.{layer_idx}"
        
        # Load weights
        ln1_w = read_tensor(f, header[f"{p}.input_layernorm.weight"], data_start)
        ln2_w = read_tensor(f, header[f"{p}.post_attention_layernorm.weight"], data_start)
        
        q_data = read_tensor(f, header[f"{p}.self_attn.q_proj.weight._data"], data_start)
        q_scale = read_tensor(f, header[f"{p}.self_attn.q_proj.weight._scale"], data_start)
        k_data = read_tensor(f, header[f"{p}.self_attn.k_proj.weight._data"], data_start)
        k_scale = read_tensor(f, header[f"{p}.self_attn.k_proj.weight._scale"], data_start)
        v_data = read_tensor(f, header[f"{p}.self_attn.v_proj.weight._data"], data_start)
        v_scale = read_tensor(f, header[f"{p}.self_attn.v_proj.weight._scale"], data_start)
        o_data = read_tensor(f, header[f"{p}.self_attn.o_proj.weight._data"], data_start)
        o_scale = read_tensor(f, header[f"{p}.self_attn.o_proj.weight._scale"], data_start)
        
        q_weight = (q_data.astype(np.float32) * q_scale.astype(np.float32)).astype(np.float32)
        k_weight = (k_data.astype(np.float32) * k_scale.astype(np.float32)).astype(np.float32)
        v_weight = (v_data.astype(np.float32) * v_scale.astype(np.float32)).astype(np.float32)
        o_weight = (o_data.astype(np.float32) * o_scale.astype(np.float32)).astype(np.float32)
        
        # QK norm weights
        qn_w = read_tensor(f, header[f"{p}.self_attn.q_norm.weight"], data_start)
        kn_w = read_tensor(f, header[f"{p}.self_attn.k_norm.weight"], data_start)
        
        # FFN
        gw_data = read_tensor(f, header[f"{p}.mlp.gate_proj.weight._data"], data_start)
        gw_scale = read_tensor(f, header[f"{p}.mlp.gate_proj.weight._scale"], data_start)
        uw_data = read_tensor(f, header[f"{p}.mlp.up_proj.weight._data"], data_start)
        uw_scale = read_tensor(f, header[f"{p}.mlp.up_proj.weight._scale"], data_start)
        dw_data = read_tensor(f, header[f"{p}.mlp.down_proj.weight._data"], data_start)
        dw_scale = read_tensor(f, header[f"{p}.mlp.down_proj.weight._scale"], data_start)
        
        gw = (gw_data.astype(np.float32) * gw_scale.astype(np.float32)).astype(np.float32)
        uw = (uw_data.astype(np.float32) * uw_scale.astype(np.float32)).astype(np.float32)
        dw = (dw_data.astype(np.float32) * dw_scale.astype(np.float32)).astype(np.float32)
        
        # ─── Forward ───
        # Pre-norm
        normed = rmsnorm(hidden, ln1_w)
        
        # QKV
        q = normed @ q_weight.T  # [S, QKV_DIM]
        k = normed @ k_weight.T  # [S, KV_DIM]
        v = normed @ v_weight.T  # [S, KV_DIM]
        
        # Reshape to [H, S, D]
        q = q.reshape(seq_len, NUM_Q_HEADS, HEAD_DIM).transpose(1, 0, 2)
        k = k.reshape(seq_len, NUM_KV_HEADS, HEAD_DIM).transpose(1, 0, 2)
        v = v.reshape(seq_len, NUM_KV_HEADS, HEAD_DIM).transpose(1, 0, 2)
        
        # QK norm (per-head RMSNorm with weight)
        # qn_w: [HEAD_DIM], applied per head
        for h in range(NUM_Q_HEADS):
            q[h] = rmsnorm_noscale(q[h]) * qn_w
        for h in range(NUM_KV_HEADS):
            k[h] = rmsnorm_noscale(k[h]) * kn_w
        
        # Attention
        # Expand K,V for GQA
        ratio = NUM_Q_HEADS // NUM_KV_HEADS
        if ratio > 1:
            k_exp = np.repeat(k, ratio, axis=0)
            v_exp = np.repeat(v, ratio, axis=0)
        else:
            k_exp, v_exp = k, v
        
        # Apply RoPE
        q = apply_rope(q, cos, sin)
        k_exp = apply_rope(k_exp, cos, sin)
        
        # Scaled dot-product
        scale = 1.0 / np.sqrt(HEAD_DIM)
        # [Q_H, S, D] @ [Q_H, D, S] -> [Q_H, S, S]
        scores = np.matmul(q, k_exp.transpose(0, 2, 1)) * scale
        
        # Causal mask
        mask = np.triu(np.full_like(scores, -np.inf), k=1)
        scores = scores + mask
        
        # Softmax
        scores_max = np.max(scores, axis=-1, keepdims=True)
        exp_scores = np.exp(scores - scores_max)
        attn_weights = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)
        
        # [Q_H, S, S] @ [Q_H, S, D] -> [Q_H, S, D]
        attn_out = np.matmul(attn_weights, v_exp)
        
        # Reshape: [Q_H, S, D] -> [S, QKV_DIM]
        attn_out = attn_out.transpose(1, 0, 2).reshape(seq_len, QKV_DIM)
        
        # Output projection
        attn_out = attn_out @ o_weight.T
        
        # Residual
        hidden = hidden + attn_out
        
        # Pre-FFN norm
        normed2 = rmsnorm(hidden, ln2_w)
        
        # SwiGLU FFN
        gate = normed2 @ gw.T
        up = normed2 @ uw.T
        silu_gate = gate / (1.0 + np.exp(-gate))
        ffn_out = (silu_gate * up) @ dw.T
        
        # Residual
        hidden = hidden + ffn_out
        
        # Free memory
        del ln1_w, ln2_w, q_weight, k_weight, v_weight, o_weight, gw, uw, dw
        del q, k, v, k_exp, v_exp, scores, attn_weights, attn_out, gate, up, silu_gate, ffn_out
    
    # NOTE: H3 uses UNNORMALIZED output from layer 49 (no final norm)
    # Reference: helpers.py line 3: "H3 consumes the unnormalised output"
    # Reference: loading.py line 586: language_model.norm = torch.nn.Identity()
    print("Skipping final norm (H3 uses unnormalized output)...")
    
    f.close()
    
    print(f"Output: {hidden.shape}, range=[{hidden.min():.6f}, {hidden.max():.6f}]")
    
    # Save
    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
    with open(output_path, 'wb') as out:
        out.write(struct.pack('ii', hidden.shape[0], hidden.shape[1]))
        out.write(hidden.astype(np.float32).tobytes())
    
    print(f"Saved to {output_path}")
    print("DONE!")

if __name__ == '__main__':
    main()
