#!/usr/bin/env python3
"""
PyTorch VAE decoder for H3 video — bit-exact Wan2GP reference.
Implements the exact Wan2GP algorithm:
  post_quant_conv -> x_embedder -> register+cls tokens -> 36 transformer blocks
  Each block: norm1 -> QKV -> QK norm -> RoPE -> attention -> to_out -> scale1 -> residual
              norm2 -> SwiGLU FFN -> scale2 -> residual
  Final: norm_out (LayerNorm) -> proj_out -> strip tokens -> [3136, 3072]
"""
import torch
import numpy as np
import sys
import os

def main():
    os.environ['PYTHONPATH'] = ''
    os.environ['HOME'] = os.environ.get('HOME', 'C:\\Users\\eman5')
    os.environ['USERPROFILE'] = os.environ.get('USERPROFILE', 'C:\\Users\\eman5')

    if len(sys.argv) != 4:
        print("Usage: python vae_decode_pytorch.py <input_file> <output_file> <safetensors_path>")
        return 1

    input_file = sys.argv[1]
    output_file = sys.argv[2]
    safetensors_path = sys.argv[3]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load weights
    from safetensors.torch import load_file
    print(f"Loading weights from {safetensors_path}...")
    weights = load_file(safetensors_path)
    w = {k: v.to(device, dtype=torch.float32) for k, v in weights.items()}

    # Load input latents [seq_lat, latent_ch] with 8-byte header (2 x int32)
    print(f"Loading latents from {input_file}...")
    with open(input_file, 'rb') as f:
        header = np.fromfile(f, dtype=np.int32, count=2)
        data = np.fromfile(f, dtype=np.float32)
    seq_lat, latent_ch = header
    latents = torch.from_numpy(data.reshape(seq_lat, latent_ch)).contiguous()
    latents = latents.to(device, dtype=torch.float32).clone()
    print(f"Latents shape: {latents.shape}, range: [{latents.min():.4f}, {latents.max():.4f}]")

    # Architecture constants
    HIDDEN = 2048
    HEADS = 32
    HEAD_DIM = 64
    ROPE_DIM = 48  # HEAD_DIM * 0.75
    BLOCKS = 36
    OUT_DIM = 3072  # 3 * 4 * 16 * 16

    # Post quant conv: Linear(24, 24)
    pq_w = w["post_quant_conv.weight"].reshape(24, 24)
    pq_b = w["post_quant_conv.bias"]
    hidden = torch.nn.functional.linear(latents, pq_w, pq_b)
    print(f"After post_quant_conv: range=[{hidden.min():.4f}, {hidden.max():.4f}]")

    # x_embedder: Linear(24, 2048)
    hidden = torch.nn.functional.linear(hidden, w["decoder.x_embedder.weight"], w["decoder.x_embedder.bias"])
    hidden = hidden.reshape(1, seq_lat, HIDDEN)

    # Append register tokens + cls token
    reg = w["decoder.register_tokens"]  # [1, 4, 2048]
    cls_tok = torch.zeros((1, 1, HIDDEN), device=device)
    hidden = torch.cat([hidden, reg, cls_tok], dim=1)  # [1, 3141, 2048]
    seq_full = hidden.shape[1]
    print(f"After append tokens: shape={hidden.shape}")

    # RoPE position IDs
    # Grid: T=7, H=16, W=28 -> 7*16*28 = 3136 positions + 5 special tokens
    T, H, W = 7, 16, 28
    grids = [2.0 * (torch.arange(0.5, s, device=device) / s) - 1.0 for s in (T, H, W)]
    pos_ids = torch.stack(torch.meshgrid(*grids, indexing="ij"), dim=-1).reshape(-1, 3).unsqueeze(0)
    suffix = torch.zeros((1, 5, 3), device=device)
    pos_ids = torch.cat([pos_ids, suffix], dim=1)  # [1, 3141, 3]

    # RoPE frequencies: inv_freq[i] = 1 / (100.0 ** (2*i / ROPE_DIM)) for i in 0..7
    # But Wan2GP uses: inv_freq = 1/(100^[0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875])
    # which is 1/(100^(arange(0, 1, 2*3/ROPE_DIM))) = 1/(100^(arange(0, 8)/8))
    inv_freq = 1.0 / (100.0 ** torch.arange(0, 1, 2.0 * 3 / ROPE_DIM, device=device, dtype=torch.float32))
    # angles: [1, 3141, 3, 8] -> flatten last two dims -> [1, 3141, 24] -> tile(2) -> [1, 3141, 48]
    angles = 2.0 * np.pi * pos_ids.unsqueeze(-1) * inv_freq.reshape(1, 1, 1, -1)
    angles = angles.flatten(2, 3).tile(2).unsqueeze(2)  # [1, 3141, 1, 48]
    cos_emb = angles.cos()
    sin_emb = angles.sin()

    # Transformer blocks
    print(f"Running {BLOCKS} transformer blocks...")
    for bl in range(BLOCKS):
        if bl % 6 == 0:
            print(f"  Block {bl+1}/{BLOCKS}...")

        p = f"decoder.transformer_blocks.{bl}."

        # norm1 (RMSNorm with weight, eps=1e-5)
        x_norm = torch.nn.functional.rms_norm(hidden, (HIDDEN,), w[f"{p}norm1.weight"], eps=1e-5)

        # QKV projection: [1, seq_full, 2048] -> [1, seq_full, 6144]
        qkv = torch.nn.functional.linear(x_norm, w[f"{p}attn.to_qkv.weight"], w[f"{p}attn.to_qkv.bias"])

        # Reshape to [1, seq_full, HEADS, 3, HEAD_DIM] and unbind
        # Weight is interleaved per-head: [h0_q, h0_k, h0_v, h1_q, ...]
        qkv_reshaped = qkv.reshape(1, seq_full, HEADS, 3, HEAD_DIM)
        q, k, v = qkv_reshaped.unbind(dim=3)  # each [1, seq_full, HEADS, HEAD_DIM]

        # QK norm: per-head RMSNorm without weight, eps=1e-5
        q = q / torch.sqrt((q * q).mean(dim=-1, keepdim=True) + 1e-5)
        k = k / torch.sqrt((k * k).mean(dim=-1, keepdim=True) + 1e-5)

        # RoPE: apply to first ROPE_DIM dimensions
        # Split into first-half and second-half, apply rotation
        q_rot = q[..., :ROPE_DIM]
        k_rot = k[..., :ROPE_DIM]
        q_first, q_second = q_rot.chunk(2, dim=-1)
        k_first, k_second = k_rot.chunk(2, dim=-1)
        half = ROPE_DIM // 2  # 24

        # Compute as NEW tensors (avoid in-place modification bug)
        q_first_out = q_first * cos_emb[..., :half] - q_second * sin_emb[..., :half]
        q_second_out = q_second * cos_emb[..., half:] + q_first * sin_emb[..., half:]
        k_first_out = k_first * cos_emb[..., :half] - k_second * sin_emb[..., :half]
        k_second_out = k_second * cos_emb[..., half:] + k_first * sin_emb[..., half:]

        # Copy back (like Wan2GP does with .copy_())
        q[..., :half].copy_(q_first_out)
        q[..., half:ROPE_DIM].copy_(q_second_out)
        k[..., :half].copy_(k_first_out)
        k[..., half:ROPE_DIM].copy_(k_second_out)

        # Attention: transpose to [1, HEADS, seq_full, HEAD_DIM]
        q_t = q.transpose(1, 2)
        k_t = k.transpose(1, 2)
        v_t = v.transpose(1, 2)

        # Scaled dot-product attention
        scale = 1.0 / np.sqrt(HEAD_DIM)
        scores = torch.matmul(q_t, k_t.transpose(-2, -1)) * scale
        attn_w = torch.nn.functional.softmax(scores, dim=-1)
        attn_out = torch.matmul(attn_w, v_t)

        # Transpose back: [1, seq_full, HEADS, HEAD_DIM] -> [1, seq_full, HIDDEN]
        attn_out = attn_out.transpose(1, 2).reshape(1, seq_full, HIDDEN)

        # Output projection + scale1 + residual
        attn_out = torch.nn.functional.linear(attn_out, w[f"{p}attn.to_out.weight"], w[f"{p}attn.to_out.bias"])
        attn_out = attn_out * w[f"{p}scale1"].view(1, 1, -1)
        hidden = hidden + attn_out

        # norm2 (RMSNorm with weight, eps=1e-5)
        x_norm = torch.nn.functional.rms_norm(hidden, (HIDDEN,), w[f"{p}norm2.weight"], eps=1e-5)

        # FFN: SwiGLU
        ff = torch.nn.functional.linear(x_norm, w[f"{p}ff.w1.weight"], w[f"{p}ff.w1.bias"])
        gate, value = ff.chunk(2, dim=-1)
        ff = torch.nn.functional.silu(gate) * value
        ff = torch.nn.functional.linear(ff, w[f"{p}ff.w2.weight"], w[f"{p}ff.w2.bias"])
        ff = ff * w[f"{p}scale2"].view(1, 1, -1)
        hidden = hidden + ff

    print(f"After transformer: range=[{hidden.min():.4f}, {hidden.max():.4f}]")

    # Final norm_out (LayerNorm, not RMSNorm)
    mean = hidden.mean(dim=-1, keepdim=True)
    var = hidden.var(dim=-1, keepdim=True, unbiased=False)
    hidden = (hidden - mean) / torch.sqrt(var + 1e-5)
    hidden = hidden * w["decoder.norm_out.weight"] + w["decoder.norm_out.bias"]

    # proj_out: Linear(2048, 3072)
    hidden = torch.nn.functional.linear(hidden, w["decoder.proj_out.weight"], w["decoder.proj_out.bias"])

    # Strip register + cls tokens
    output = hidden[:, :seq_lat, :]
    print(f"Output: shape={output.shape}, range=[{output.min():.4f}, {output.max():.4f}]")

    # Save output with 8-byte header
    output_np = output.detach().cpu().numpy().astype(np.float32)
    with open(output_file, 'wb') as f:
        header = np.array([seq_lat, OUT_DIM], dtype=np.int32)
        f.write(header.tobytes())
        f.write(output_np.tobytes())

    print(f"VAE output saved to {output_file} [{seq_lat}, {OUT_DIM}]")
    print(f"  range: [{output_np.min():.6f}, {output_np.max():.6f}] mean={output_np.mean():.6f}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
