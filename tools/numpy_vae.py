#!/usr/bin/env python3
"""Minimal numpy VAE decoder for H3 video - matches Wan2GP architecture exactly."""
import numpy as np
import struct

def load_safetensors(path):
    import safetensors
    tensors = {}
    with safetensors.safe_open(path, framework="np") as f:
        for key in f.keys():
            tensors[key] = f.get_tensor(key).astype(np.float32)
    return tensors

def linear(x, w, b=None):
    out = x @ w.T
    if b is not None:
        out = out + b
    return out

def rmsnorm(x, weight, eps=1e-6):
    rms = np.sqrt(np.mean(x**2, axis=-1, keepdims=True) + eps)
    return x / rms * weight

def attention(q, k, v, num_heads, head_dim):
    batch, seq, _ = q.shape
    q = q.reshape(batch, seq, num_heads, head_dim).transpose(0, 2, 1, 3).reshape(batch*num_heads, seq, head_dim)
    k = k.reshape(batch, seq, num_heads, head_dim).transpose(0, 2, 1, 3).reshape(batch*num_heads, seq, head_dim)
    v = v.reshape(batch, seq, num_heads, head_dim).transpose(0, 2, 1, 3).reshape(batch*num_heads, seq, head_dim)
    scale = 1.0 / np.sqrt(head_dim)
    scores = np.matmul(q, k.transpose(0, 2, 1)) * scale
    scores = scores - np.max(scores, axis=-1, keepdims=True)
    exp_scores = np.exp(scores)
    attn_weights = exp_scores / (np.sum(exp_scores, axis=-1, keepdims=True) + 1e-10)
    out = np.matmul(attn_weights, v)
    out = out.reshape(batch, num_heads, seq, head_dim).transpose(0, 2, 1, 3).reshape(batch, seq, -1)
    return out

def swiglu(x):
    gate, value = np.split(x, 2, axis=-1)
    return gate / (1.0 + np.exp(-gate)) * value

def main():
    print("Loading VAE weights...")
    tensors = load_safetensors("D:/code/Wan2GP/ckpts/MiniMax-H3-video_vae_fp16.safetensors")
    print(f"Loaded {len(tensors)} tensors")

    print("Loading latents...")
    latents = np.load("build/latents_input.npy")  # [1, 24, 7, 16, 28]
    print(f"Latents: shape={latents.shape}")

    batch, channels, t, h, w = latents.shape
    num_patches = t * h * w  # 3136

    # Post quant conv: [24, 24] 1x1x1
    pq_weight = tensors["post_quant_conv.weight"].reshape(24, 24)
    pq_bias = tensors["post_quant_conv.bias"]
    latents_flat = latents.transpose(0, 2, 3, 4, 1).reshape(-1, channels)
    hidden = linear(latents_flat, pq_weight, pq_bias)
    print(f"After post_quant_conv: range=[{hidden.min():.4f}, {hidden.max():.4f}]")

    # x_embedder: Linear(24, 2048)
    hidden = linear(hidden, tensors["decoder.x_embedder.weight"], tensors["decoder.x_embedder.bias"])
    hidden = hidden.reshape(1, num_patches, 2048)
    print(f"After x_embedder: range=[{hidden.min():.4f}, {hidden.max():.4f}]")

    # Append register tokens + cls token
    reg_tokens = tensors["decoder.register_tokens"]  # [1, 4, 2048]
    cls_token = np.zeros((1, 1, 2048), dtype=np.float32)
    hidden = np.concatenate([hidden, reg_tokens, cls_token], axis=1)  # [1, 3141, 2048]
    print(f"After append tokens: shape={hidden.shape}")

    # Transformer blocks (Wan2GP architecture with norm1/norm2/scale1/scale2)
    num_blocks = 36
    num_heads = 32
    head_dim = 64
    hidden_dim = 2048

    import os as _os
    _lim = _os.environ.get("H3_NVAE_BLOCKS")
    if _lim:                      # bisect the decoder body against the torch path
        num_blocks = max(1, min(int(_lim), num_blocks))
        print(f"BLOCK LIMIT: running {num_blocks} of 36 blocks")
    out_suffix = f"_b{num_blocks}" if _lim else ""
    for bl in range(num_blocks):
        if bl % 6 == 0:
            print(f"Block {bl}/{num_blocks}...")
        p = f"decoder.transformer_blocks.{bl}."

        # norm1 -> attention -> scale1 -> residual
        norm1 = rmsnorm(hidden, tensors[f"{p}norm1.weight"])
        qkv = linear(norm1, tensors[f"{p}attn.to_qkv.weight"], tensors[f"{p}attn.to_qkv.bias"])
        q = qkv[:, :, :hidden_dim]
        k = qkv[:, :, hidden_dim:2*hidden_dim]
        v = qkv[:, :, 2*hidden_dim:]
        attn_out = attention(q, k, v, num_heads, head_dim)
        attn_out = linear(attn_out, tensors[f"{p}attn.to_out.weight"], tensors[f"{p}attn.to_out.bias"])
        attn_out = attn_out * tensors[f"{p}scale1"].reshape(1, 1, -1)
        hidden = hidden + attn_out

        # norm2 -> FFN -> scale2 -> residual
        norm2 = rmsnorm(hidden, tensors[f"{p}norm2.weight"])
        ff = linear(norm2, tensors[f"{p}ff.w1.weight"], tensors[f"{p}ff.w1.bias"])
        ff = swiglu(ff)
        ff = linear(ff, tensors[f"{p}ff.w2.weight"], tensors[f"{p}ff.w2.bias"])
        ff = ff * tensors[f"{p}scale2"].reshape(1, 1, -1)
        hidden = hidden + ff

    print(f"After transformer: range=[{hidden.min():.4f}, {hidden.max():.4f}]")

    # Final norm + proj_out
    hidden = rmsnorm(hidden, tensors["decoder.norm_out.weight"])
    hidden = linear(hidden, tensors["decoder.proj_out.weight"], tensors["decoder.proj_out.bias"])

    # Strip register + cls tokens
    output = hidden[:, :num_patches, :]
    print(f"Output: shape={output.shape}, range=[{output.min():.4f}, {output.max():.4f}]")

    # Save
    output_flat = output.reshape(num_patches, 3072)
    with open(f"build/h3_vae_numpy{out_suffix}.bin", "wb") as f:
        header = np.array([num_patches, 3072], dtype=np.int32)
        f.write(header.tobytes())
        f.write(output_flat.astype(np.float32).tobytes())
    print(f"Saved h3_vae_numpy{out_suffix}.bin")

if __name__ == "__main__":
    main()
