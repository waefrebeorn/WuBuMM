#!/usr/bin/env python3
"""Torch VAE reference with FIXED RoPE (no in-place modification bug)."""
import torch
import numpy as np
import struct
import os

os.environ['PYTHONPATH'] = ''

def main():
    device = torch.device("cuda")
    
    import safetensors.torch
    w = safetensors.torch.load_file("D:/code/Wan2GP/ckpts/MiniMax-H3-video_vae_fp16.safetensors")
    w = {k: v.to(device, dtype=torch.float32) for k, v in w.items()}
    
    with open("build/h3_dit_for_vae.bin", 'rb') as f:
        dims = struct.unpack('ii', f.read(8))
        latents_np = np.frombuffer(f.read(), dtype=np.float32).reshape(dims[0], dims[1])
    latents = torch.from_numpy(latents_np.copy()).to(device, dtype=torch.float32)
    seq_lat, latent_ch = latents.shape
    
    HIDDEN = 2048
    HEADS = 32
    HEAD_DIM = 64
    ROPE_DIM = 48
    BLOCKS = 36
    
    # Post quant conv
    pq_w = w["post_quant_conv.weight"].reshape(24, 24)
    pq_b = w["post_quant_conv.bias"]
    hidden = torch.nn.functional.linear(latents, pq_w, pq_b)
    
    # x_embedder
    hidden = torch.nn.functional.linear(hidden, w["decoder.x_embedder.weight"], w["decoder.x_embedder.bias"])
    hidden = hidden.reshape(1, seq_lat, HIDDEN)
    
    # Append register + cls tokens
    reg = w["decoder.register_tokens"]
    cls_tok = torch.zeros((1, 1, HIDDEN), device=device)
    hidden = torch.cat([hidden, reg, cls_tok], dim=1)
    seq_full = hidden.shape[1]
    
    # RoPE
    t, h, w_dim = 7, 16, 28
    grids = [2.0 * (torch.arange(0.5, s, device=device) / s) - 1.0 for s in (t, h, w_dim)]
    pos_ids = torch.stack(torch.meshgrid(*grids, indexing="ij"), dim=-1).reshape(-1, 3).unsqueeze(0)
    suffix = torch.zeros((1, 5, 3), device=device)
    pos_ids = torch.cat([pos_ids, suffix], dim=1)
    
    inv_freq = 1.0 / (100.0 ** torch.arange(0, 1, 2*3/ROPE_DIM, device=device, dtype=torch.float32))
    angles = 2.0 * np.pi * pos_ids.unsqueeze(-1) * inv_freq.reshape(1,1,1,-1)
    angles = angles.flatten(2, 3).tile(2).unsqueeze(2)
    cos_emb = angles.cos()
    sin_emb = angles.sin()
    
    # Transformer blocks
    for bl in range(BLOCKS):
        p = f"decoder.transformer_blocks.{bl}."
        
        # norm1
        x_norm = torch.nn.functional.rms_norm(hidden, (HIDDEN,), w[f"{p}norm1.weight"], eps=1e-5)
        
        # QKV
        qkv = torch.nn.functional.linear(x_norm, w[f"{p}attn.to_qkv.weight"], w[f"{p}attn.to_qkv.bias"])
        qkv = qkv.reshape(1, seq_full, HEADS, 3, HEAD_DIM)
        q, k, v = qkv.unbind(dim=3)
        
        # QK norm (no weight, eps=1e-5)
        q = q / torch.sqrt((q*q).mean(dim=-1, keepdim=True) + 1e-5)
        k = k / torch.sqrt((k*k).mean(dim=-1, keepdim=True) + 1e-5)
        
        # RoPE - FIXED: use intermediate tensors to avoid in-place modification bug
        q_rot = q[..., :ROPE_DIM]
        k_rot = k[..., :ROPE_DIM]
        q_first, q_second = q_rot.chunk(2, dim=-1)
        k_first, k_second = k_rot.chunk(2, dim=-1)
        half = ROPE_DIM // 2
        
        # Compute outputs as NEW tensors (not views)
        q_first_out = q_first * cos_emb[..., :half] - q_second * sin_emb[..., :half]
        q_second_out = q_second * cos_emb[..., half:] + q_first * sin_emb[..., half:]
        k_first_out = k_first * cos_emb[..., :half] - k_second * sin_emb[..., :half]
        k_second_out = k_second * cos_emb[..., half:] + k_first * sin_emb[..., half:]
        
        # Copy back (like Wan2GP does)
        q[..., :half].copy_(q_first_out)
        q[..., half:ROPE_DIM].copy_(q_second_out)
        k[..., :half].copy_(k_first_out)
        k[..., half:ROPE_DIM].copy_(k_second_out)
        
        # Attention in F32
        q_t = q.transpose(1, 2)
        k_t = k.transpose(1, 2)
        v_t = v.transpose(1, 2)
        scale = 1.0 / np.sqrt(HEAD_DIM)
        scores = torch.matmul(q_t, k_t.transpose(-2, -1)) * scale
        attn_w = torch.nn.functional.softmax(scores, dim=-1)
        attn_out = torch.matmul(attn_w, v_t)
        attn_out = attn_out.transpose(1, 2).reshape(1, seq_full, HIDDEN)
        
        # Output proj + scale1 + residual
        attn_out = torch.nn.functional.linear(attn_out, w[f"{p}attn.to_out.weight"], w[f"{p}attn.to_out.bias"])
        attn_out = attn_out * w[f"{p}scale1"].view(1, 1, -1)
        hidden = hidden + attn_out
        
        # norm2
        x_norm = torch.nn.functional.rms_norm(hidden, (HIDDEN,), w[f"{p}norm2.weight"], eps=1e-5)
        
        # FFN
        ff = torch.nn.functional.linear(x_norm, w[f"{p}ff.w1.weight"], w[f"{p}ff.w1.bias"])
        gate, value = ff.chunk(2, dim=-1)
        ff = torch.nn.functional.silu(gate) * value
        ff = torch.nn.functional.linear(ff, w[f"{p}ff.w2.weight"], w[f"{p}ff.w2.bias"])
        ff = ff * w[f"{p}scale2"].view(1, 1, -1)
        hidden = hidden + ff
        
        if bl == 0:
            np_out = hidden[:, :seq_lat, :].detach().cpu().numpy().astype(np.float32)
            with open("build/torch4_block0_fixed.bin", 'wb') as f:
                header = np.array([seq_lat, HIDDEN], dtype=np.int32)
                f.write(header.tobytes())
                f.write(np_out.tobytes())
            print(f"Block 0 (FIXED RoPE) saved: range=[{np_out.min():.4f}, {np_out.max():.4f}]")
    
    # Final LayerNorm
    mean = hidden.mean(dim=-1, keepdim=True)
    var = hidden.var(dim=-1, keepdim=True, unbiased=False)
    hidden = (hidden - mean) / torch.sqrt(var + 1e-5)
    hidden = hidden * w["decoder.norm_out.weight"] + w["decoder.norm_out.bias"]
    
    # proj_out
    hidden = torch.nn.functional.linear(hidden, w["decoder.proj_out.weight"], w["decoder.proj_out.bias"])
    
    # Strip register + cls
    output = hidden[:, :seq_lat, :]
    np_out = output.detach().cpu().numpy().astype(np.float32)
    with open("build/torch4_final_fixed.bin", 'wb') as f:
        header = np.array([seq_lat, 3072], dtype=np.int32)
        f.write(header.tobytes())
        f.write(np_out.tobytes())
    print(f"Final (FIXED RoPE) saved: range=[{np_out.min():.4f}, {np_out.max():.4f}], std={np_out.std():.4f}")

if __name__ == "__main__":
    main()
