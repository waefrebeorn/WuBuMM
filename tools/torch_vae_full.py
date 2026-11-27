#!/usr/bin/env python3
"""Torch VAE reference with stage dumps for comparison."""
import torch
import numpy as np
import struct
import os, sys

os.environ['PYTHONPATH'] = ''

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    # Load weights
    import safetensors.torch
    weights = safetensors.torch.load_file("D:/code/Wan2GP/ckpts/MiniMax-H3-video_vae_fp16.safetensors")
    weights = {k: v.to(device, dtype=torch.float32) for k, v in weights.items()}
    
    # Load latents
    with open("build/h3_dit_for_vae.bin", 'rb') as f:
        dims = struct.unpack('ii', f.read(8))
        latents_np = np.frombuffer(f.read(), dtype=np.float32).reshape(dims[0], dims[1])
    
    latents = torch.from_numpy(latents_np).to(device, dtype=torch.float32)
    seq_lat, latent_ch = latents.shape  # 3136, 24
    
    VAE_HIDDEN = 2048
    VAE_HEADS = 32
    VAE_HEAD_DIM = 64
    VAE_FF_HID = 8192
    VAE_FF_OUT = 16384
    VAE_OUT = 3072
    
    def save_bin(name, data):
        """Save tensor as raw f32 with 2-int header."""
        d = data.detach().cpu().numpy().astype(np.float32)
        with open(f"build/torch_{name}.bin", 'wb') as f:
            header = np.array(d.shape, dtype=np.int32)
            f.write(header.tobytes())
            f.write(d.tobytes())
        print(f"  saved torch_{name}.bin {d.shape}")
    
    # Post quant conv
    pq_w = weights["post_quant_conv.weight"].reshape(24, 24)
    pq_b = weights["post_quant_conv.bias"]
    pq_out = torch.nn.functional.linear(latents, pq_w, pq_b)
    save_bin("post_quant", pq_out)
    
    # x_embedder
    hidden = torch.nn.functional.linear(pq_out, weights["decoder.x_embedder.weight"], weights["decoder.x_embedder.bias"])
    hidden = hidden.reshape(1, seq_lat, VAE_HIDDEN)
    save_bin("x_embed", hidden.squeeze(0))
    
    # Append register + cls tokens
    reg = weights["decoder.register_tokens"]  # [1, 4, 2048]
    cls_tok = torch.zeros((1, 1, VAE_HIDDEN), device=device)
    hidden = torch.cat([hidden, reg, cls_tok], dim=1)
    seq_full = hidden.shape[1]  # 3141
    print(f"seq_full = {seq_full}")
    
    # Compute RoPE
    # Position IDs
    t, h, w = 7, 16, 28
    grids = [2.0 * (torch.arange(0.5, s, device=device) / s) - 1.0 for s in (t, h, w)]
    pos_ids = torch.stack(torch.meshgrid(*grids, indexing="ij"), dim=-1).reshape(-1, 3)
    suffix = torch.zeros((5, 3), device=device)
    pos_ids = torch.cat([pos_ids, suffix], dim=0).unsqueeze(0)  # [1, 3141, 3]
    
    # RoPE: dim=48, theta=100, num_axes=3
    rope_dim = 48
    theta = 100.0
    num_axes = 3
    inv_freq = 1.0 / (theta ** torch.arange(0, 1, 2*num_axes/rope_dim, device=device, dtype=torch.float32))
    angles = 2.0 * torch.tensor(np.pi) * pos_ids.unsqueeze(-1) * inv_freq.reshape(1,1,1,-1)  # [1, 3141, 3, 8]
    angles = angles.flatten(2, 3)  # [1, 3141, 24]
    angles = angles.tile(2)  # [1, 3141, 48]
    angles = angles.unsqueeze(2)  # [1, 3141, 1, 48] (broadcast over heads)
    cos_emb = angles.cos()
    sin_emb = angles.sin()
    
    # Transformer blocks
    num_blocks = 36
    for bl in range(num_blocks):
        p = f"decoder.transformer_blocks.{bl}."
        
        # norm1
        norm1 = torch.nn.functional.rms_norm(hidden, (VAE_HIDDEN,), weights[f"{p}norm1.weight"], eps=1e-5)
        
        # QKV
        qkv = torch.nn.functional.linear(norm1, weights[f"{p}attn.to_qkv.weight"], weights[f"{p}attn.to_qkv.bias"])
        qkv = qkv.reshape(1, seq_full, VAE_HEADS, 3, VAE_HEAD_DIM)
        q, k, v = qkv.unbind(dim=3)  # each [1, 3141, 32, 64]
        
        # QK norm
        q = torch.nn.functional.rms_norm(q, (VAE_HEAD_DIM,), None, eps=1e-5)
        k = torch.nn.functional.rms_norm(k, (VAE_HEAD_DIM,), None, eps=1e-5)
        
        # RoPE
        rotary_dim = cos_emb.shape[-1]  # 48
        q_rot = q[..., :rotary_dim]
        k_rot = k[..., :rotary_dim]
        q_first, q_second = q_rot.chunk(2, dim=-1)
        k_first, k_second = k_rot.chunk(2, dim=-1)
        cos_first = cos_emb[..., :rotary_dim//2]
        cos_second = cos_emb[..., rotary_dim//2:]
        sin_first = sin_emb[..., :rotary_dim//2]
        sin_second = sin_emb[..., rotary_dim//2:]
        q[..., :rotary_dim//2] = q_first * cos_first - q_second * sin_first
        q[..., rotary_dim//2:rotary_dim] = q_second * cos_second + q_first * sin_second
        k[..., :rotary_dim//2] = k_first * cos_first - k_second * sin_first
        k[..., rotary_dim//2:rotary_dim] = k_second * cos_second + k_first * sin_second
        
        # Attention
        q_t = q.transpose(1, 2)  # [1, 32, 3141, 64]
        k_t = k.transpose(1, 2)
        v_t = v.transpose(1, 2)
        scale = 1.0 / np.sqrt(VAE_HEAD_DIM)
        scores = torch.matmul(q_t, k_t.transpose(-2, -1)) * scale
        attn_w = torch.nn.functional.softmax(scores, dim=-1)
        attn_out = torch.matmul(attn_w, v_t)
        attn_out = attn_out.transpose(1, 2).reshape(1, seq_full, VAE_HIDDEN)
        
        # Output proj
        attn_out = torch.nn.functional.linear(attn_out, weights[f"{p}attn.to_out.weight"], weights[f"{p}attn.to_out.bias"])
        attn_out = attn_out * weights[f"{p}scale1"].view(1, 1, -1)
        hidden = hidden + attn_out
        
        # norm2
        norm2 = torch.nn.functional.rms_norm(hidden, (VAE_HIDDEN,), weights[f"{p}norm2.weight"], eps=1e-5)
        
        # FFN
        ff = torch.nn.functional.linear(norm2, weights[f"{p}ff.w1.weight"], weights[f"{p}ff.w1.bias"])
        gate, value = ff.chunk(2, dim=-1)
        ff = torch.nn.functional.silu(gate) * value
        ff = torch.nn.functional.linear(ff, weights[f"{p}ff.w2.weight"], weights[f"{p}ff.w2.bias"])
        ff = ff * weights[f"{p}scale2"].view(1, 1, -1)
        hidden = hidden + ff
        
        if bl == 0:
            save_bin("block0_out", hidden.squeeze(0))
        if bl == 35:
            save_bin("block35_out", hidden.squeeze(0))
    
    # Final LayerNorm
    mean = hidden.mean(dim=-1, keepdim=True)
    var = hidden.var(dim=-1, keepdim=True)
    hidden = (hidden - mean) / torch.sqrt(var + 1e-5)
    hidden = hidden * weights["decoder.norm_out.weight"] + weights["decoder.norm_out.bias"]
    save_bin("norm_out", hidden.squeeze(0))
    
    # proj_out
    hidden = torch.nn.functional.linear(hidden, weights["decoder.proj_out.weight"], weights["decoder.proj_out.bias"])
    
    # Strip register + cls
    output = hidden[:, :seq_lat, :]
    save_bin("final", output.squeeze(0))
    
    print(f"Final output: shape={output.shape}, range=[{output.min():.4f}, {output.max():.4f}]")

if __name__ == "__main__":
    main()
