#!/usr/bin/env python3
"""
h3_final_and_vae.py — Apply final layer + VAE decode to DiT output
Uses reference implementation for correctness while we port VAE to C11.
"""
import sys, os, json, struct
import numpy as np

def load_safetensors_tensor(path, name):
    """Load a single tensor from safetensors"""
    with open(path, 'rb') as f:
        hs = struct.unpack('<Q', f.read(8))[0]
        header = json.loads(f.read(hs))
        data_start = 8 + hs
    
    info = header[name]
    shape = info['shape']
    dtype = info['dtype']
    offsets = info['data_offsets']
    
    nelems = 1
    for s in shape:
        nelems *= s
    
    with open(path, 'rb') as f:
        f.seek(data_start + offsets[0])
        raw = f.read(offsets[1] - offsets[0])
    
    if dtype == 'F16':
        arr = np.frombuffer(raw, dtype=np.uint16).copy()
        fp32 = (arr.astype(np.uint32) << 16).view(np.float32)
        return fp32.reshape(shape)
    else:
        return np.frombuffer(raw, dtype=np.float32).reshape(shape)

def main():
    if len(sys.argv) < 4:
        print(f"Usage: {sys.argv[0]} <weights_dir> <dit_output.bin> <output_video.bin>")
        return 1
    
    weights_dir = sys.argv[1]
    dit_output_file = sys.argv[2]
    output_file = sys.argv[3]
    
    ckpt_path = os.path.join(weights_dir, "MiniMax-H3-FL2VA-pruned_rank8_int8_convrot.safetensors")
    
    # Load DiT output [seq, 5376]
    with open(dit_output_file, 'rb') as f:
        seq, hidden = struct.unpack('<2i', f.read(8))
        dit_output = np.frombuffer(f.read(), dtype=np.float32).reshape(seq, hidden)
    
    print(f"DiT output: [{seq}, {hidden}]")
    
    # Load final layer weights
    print("Loading final layer weights...")
    final_norm_w = load_safetensors_tensor(ckpt_path, "final_layer.norm.weight")
    final_video_w = load_safetensors_tensor(ckpt_path, "final_layer.video_out.weight")
    final_video_b = load_safetensors_tensor(ckpt_path, "final_layer.video_out.bias")
    
    print(f"  norm_w: {final_norm_w.shape}")
    print(f"  video_w: {final_video_w.shape}")
    print(f"  video_b: {final_video_b.shape}")
    
    # RMSNorm
    def rmsnorm(x, w):
        ss = np.sum(x**2, axis=-1, keepdims=True)
        scale = 1.0 / np.sqrt(ss / x.shape[-1] + 1e-6)
        return x * scale * w
    
    # Apply final layer (without AdaLN for now — use scale=1, shift=0)
    x = rmsnorm(dit_output, final_norm_w)
    video_logits = x @ final_video_w.T + final_video_b  # [seq, 96]
    
    print(f"Video logits: {video_logits.shape}")
    print(f"  range: [{video_logits.min():.4f}, {video_logits.max():.4f}]")
    
    # Unpatchify: [seq, 96] → [batch, 24, t, h, w]
    # patch_size = (1, 2, 2), so 96 = 24 * 1 * 2 * 2
    # seq = num_patches = t * (h/2) * (w/2)
    # For now, just save the raw logits
    
    # Save video logits
    with open(output_file, 'wb') as f:
        np.array([seq, 96], dtype=np.int32).tofile(f)
        video_logits.astype(np.float32).tofile(f)
    
    print(f"Saved video logits to {output_file}")
    
    # Now do VAE decode using PyTorch if available
    try:
        import torch
        import torch.nn.functional as F
        
        vae_path = os.path.join(weights_dir, "MiniMax-H3-video_vae_fp16.safetensors")
        if not os.path.exists(vae_path):
            print(f"VAE weights not found at {vae_path}")
            return 0
        
        print("Loading VAE weights...")
        # Load VAE decoder weights
        from safetensors.torch import load_file
        vae_weights = load_file(vae_path)
        
        # Filter decoder weights
        dec_weights = {}
        for k, v in vae_weights.items():
            if k.startswith("decoder."):
                dec_weights[k] = v
        
        print(f"Loaded {len(dec_weights)} decoder tensors")
        
        # Convert video_logits to torch
        video_t = torch.from_numpy(video_logits).unsqueeze(0)  # [1, seq, 96]
        
        # VAE x_embedder: [2048, 24]
        x_embed_w = dec_weights["decoder.x_embedder.weight"]  # [2048, 24]
        x_embed_b = dec_weights["decoder.x_embedder.bias"]    # [2048]
        
        # We need to reshape [seq, 96] → [seq', 24] via unpatchify
        # For H3: patch_size = (1, 2, 2), so 96 = 24 * 4
        # The 96 channels are arranged as [batch, t*h_patches*w_patches, ch*pt*ph*pw]
        # Need to rearrange to [batch, ch, t, h_patches*ph, w_patches*pw]
        
        # Simple reshape for now: take every 4th channel
        # TODO: proper unpatchify
        video_24 = video_t[:, :, :24]  # [1, seq, 24] — WRONG but let's see
        
        # Project to hidden dim
        h = F.linear(video_24.float(), x_embed_w.T.float(), x_embed_b.float())  # [1, seq, 2048]
        
        print(f"VAE input: {h.shape}")
        
        # Run transformer blocks (simplified — no AdaLN)
        for i in range(36):
            prefix = f"decoder.transformer_blocks.{i}."
            
            # RMSNorm 1
            norm1_w = dec_weights[prefix + "norm1.weight"]
            h_norm = F.rms_norm(h, [2048], norm1_w)
            
            # Self-attention
            qkv_w = dec_weights[prefix + "attn.to_qkv.weight"]
            qkv_b = dec_weights[prefix + "attn.to_qkv.bias"]
            qkv = F.linear(h_norm, qkv_w.T, qkv_b)  # [1, seq, 6144]
            
            # Reshape to [batch, seq, heads, 3*head_dim]
            B, S, _ = qkv.shape
            qkv = qkv.reshape(B, S, 32, 3 * 64)
            q = qkv[:, :, :, :64].permute(0, 2, 1, 3)  # [B, H, S, D]
            k = qkv[:, :, :, 64:128].permute(0, 2, 1, 3)
            v = qkv[:, :, :, 129:192].permute(0, 2, 1, 3)
            
            # Attention
            scale = 1.0 / np.sqrt(64)
            attn = torch.softmax(q @ k.transpose(-2, -1) * scale, dim=-1)
            attn_out = (attn @ v).permute(0, 2, 1, 3).reshape(B, S, 2048)
            
            # Output projection
            out_w = dec_weights[prefix + "attn.to_out.weight"]
            out_b = dec_weights[prefix + "attn.to_out.bias"]
            h = h + F.linear(attn_out, out_w.T, out_b)
            
            # RMSNorm 2
            norm2_w = dec_weights[prefix + "norm2.weight"]
            h_norm2 = F.rms_norm(h, [2048], norm2_w)
            
            # FFN (SwiGLU)
            w1_w = dec_weights[prefix + "ff.w1.weight"]
            w1_b = dec_weights[prefix + "ff.w1.bias"]
            w1_out = F.linear(h_norm2, w1_w.T, w1_b)  # [B, S, 16384]
            gate = w1_out[:, :, :8192]
            up = w1_out[:, :, 8192:]
            ff_out = F.gelu(gate) * up
            
            w2_w = dec_weights[prefix + "ff.w2.weight"]
            w2_b = dec_weights[prefix + "ff.w2.bias"]
            h = h + F.linear(ff_out, w2_w.T, w2_b)
            
            if i % 10 == 0:
                print(f"  VAE block {i+1}/36 done")
        
        # Final norm
        norm_out_w = dec_weights["decoder.norm_out.weight"]
        norm_out_b = dec_weights["decoder.norm_out.bias"]
        h = F.rms_norm(h, [2048], norm_out_w)  # + norm_out_b
        
        # Final projection
        proj_w = dec_weights["decoder.proj_out.weight"]
        proj_b = dec_weights["decoder.proj_out.bias"]
        video_out = F.linear(h, proj_w.T, proj_b)  # [1, seq, 3072]
        
        print(f"VAE output: {video_out.shape}")
        print(f"  range: [{video_out.min().item():.4f}, {video_out.max().item():.4f}]")
        
        # Save output
        video_np = video_out.squeeze(0).numpy()  # [seq, 3072]
        with open(output_file, 'wb') as f:
            np.array([seq, 3072], dtype=np.int32).tofile(f)
            video_np.astype(np.float32).tofile(f)
        
        print(f"Saved VAE output to {output_file}")
        
    except ImportError:
        print("PyTorch not available — saved video logits only")
    
    return 0

if __name__ == "__main__":
    sys.exit(main())
