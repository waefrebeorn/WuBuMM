#!/usr/bin/env python3
"""Fast CUDA VAE decoder for H3 using PyTorch.
Streams weights block-by-block to fit in 8GB VRAM.
"""
import struct, json, numpy as np, time, sys

def load_st(path, key):
    with open(path, 'rb') as f:
        hl = struct.unpack('<Q', f.read(8))[0]
        header = json.loads(f.read(hl))
        info = header[key]
        dt = info['dtype']; shape = info['shape']
        o0, o1 = info['data_offsets']
        f.seek(8 + hl + o0)
        raw = f.read(o1 - o0)
    if dt == 'F16':
        return np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape)
    elif dt == 'F32':
        return np.frombuffer(raw, dtype=np.float32).reshape(shape)
    raise ValueError(f"Unknown dtype {dt}")

def main():
    import torch
    import torch.nn.functional as F
    
    device = torch.device('cuda')
    print(f"GPU: {torch.cuda.get_device_name(0)}", file=sys.stderr)
    
    vae_path = sys.argv[1] if len(sys.argv) > 1 else r'D:\code\Wan2GP\ckpts\MiniMax-H3-video_vae_fp16.safetensors'
    input_path = sys.argv[2] if len(sys.argv) > 2 else r'C:\Users\eman5\WuBuMM\build\h3_vae_input_from_cfg3.bin'
    output_path = sys.argv[3] if len(sys.argv) > 3 else r'C:\Users\eman5\WuBuMM\build\h3_vae_cuda_output.bin'
    
    # Load input
    with open(input_path, 'rb') as f:
        dims = struct.unpack('ii', f.read(8))
        latents = np.frombuffer(f.read(), dtype=np.float32).reshape(dims[0], dims[1])
    print(f"Input: {latents.shape}, range=[{latents.min():.4f}, {latents.max():.4f}]", file=sys.stderr)
    
    H = 2048; HEADS = 32; HEAD_DIM = 64; FF_HID = 8192; FF_OUT = 16384
    LATENT_CH = 24; OUT_DIM = 3072; ROPE_DIM = 48; NUM_BLOCKS = 36
    REG_TOK = 4; CLS_TOK = 1; SUFFIX = REG_TOK + CLS_TOK
    seq_full = latents.shape[0] + SUFFIX
    
    # Load permanent weights
    print("Loading permanent weights...", file=sys.stderr)
    xew = torch.tensor(load_st(vae_path, 'decoder.x_embedder.weight'), dtype=torch.float32, device=device)
    xeb = torch.tensor(load_st(vae_path, 'decoder.x_embedder.bias'), dtype=torch.float32, device=device)
    now_w = torch.tensor(load_st(vae_path, 'decoder.norm_out.weight'), dtype=torch.float32, device=device)
    nob_w = torch.tensor(load_st(vae_path, 'decoder.norm_out.bias'), dtype=torch.float32, device=device)
    pow_w = torch.tensor(load_st(vae_path, 'decoder.proj_out.weight'), dtype=torch.float32, device=device)
    pob_w = torch.tensor(load_st(vae_path, 'decoder.proj_out.bias'), dtype=torch.float32, device=device)
    reg_tokens = torch.tensor(load_st(vae_path, 'decoder.register_tokens'), dtype=torch.float32, device=device).reshape(-1, H)
    
    # Compute RoPE
    lt, lh, lw = 7, 16, 28
    t_coords = 2.0 * (np.arange(lt) + 0.5) / lt - 1.0
    h_coords = 2.0 * (np.arange(lh) + 0.5) / lh - 1.0
    w_coords = 2.0 * (np.arange(lw) + 0.5) / lw - 1.0
    inv_freq = 1.0 / (100.0 ** (2.0 * np.arange(8) / ROPE_DIM))
    
    cos_list, sin_list = [], []
    for ti in range(lt):
        for hi in range(lh):
            for wi in range(lw):
                pos = [t_coords[ti], h_coords[hi], w_coords[wi]]
                angles = []
                for ax in range(3):
                    for f in range(8):
                        angles.append(2 * np.pi * pos[ax] * inv_freq[f])
                angles = angles + angles[:24]
                cos_list.append([np.cos(a) for a in angles[:48]])
                sin_list.append([np.sin(a) for a in angles[:48]])
    for _ in range(SUFFIX):
        cos_list.append([1.0] * 48)
        sin_list.append([0.0] * 48)
    
    cos_sin = torch.tensor(np.array(cos_list), dtype=torch.float32, device=device)
    
    # Input tensor
    x = torch.tensor(latents, dtype=torch.float32, device=device)
    
    # x_embed
    x = F.linear(x, xew, xeb)
    x = torch.cat([x, reg_tokens, torch.zeros(1, H, device=device)], dim=0)
    
    print(f"Running {NUM_BLOCKS} blocks (streaming)...", file=sys.stderr)
    t0 = time.time()
    
    with torch.no_grad():
        for bl in range(NUM_BLOCKS):
            prefix = f'decoder.transformer_blocks.{bl}'
            
            # Load block weights (streaming)
            bn1_w = torch.tensor(load_st(vae_path, f'{prefix}.norm1.weight'), dtype=torch.float32, device=device)
            bn2_w = torch.tensor(load_st(vae_path, f'{prefix}.norm2.weight'), dtype=torch.float32, device=device)
            bqkv_w = torch.tensor(load_st(vae_path, f'{prefix}.attn.to_qkv.weight'), dtype=torch.float32, device=device)
            bqkv_b = torch.tensor(load_st(vae_path, f'{prefix}.attn.to_qkv.bias'), dtype=torch.float32, device=device)
            bout_w = torch.tensor(load_st(vae_path, f'{prefix}.attn.to_out.weight'), dtype=torch.float32, device=device)
            bout_b = torch.tensor(load_st(vae_path, f'{prefix}.attn.to_out.bias'), dtype=torch.float32, device=device)
            bw1_w = torch.tensor(load_st(vae_path, f'{prefix}.ff.w1.weight'), dtype=torch.float32, device=device)
            bw1_b = torch.tensor(load_st(vae_path, f'{prefix}.ff.w1.bias'), dtype=torch.float32, device=device)
            bw2_w = torch.tensor(load_st(vae_path, f'{prefix}.ff.w2.weight'), dtype=torch.float32, device=device)
            bw2_b = torch.tensor(load_st(vae_path, f'{prefix}.ff.w2.bias'), dtype=torch.float32, device=device)
            s1 = torch.tensor(load_st(vae_path, f'{prefix}.scale1'), dtype=torch.float32, device=device)
            s2 = torch.tensor(load_st(vae_path, f'{prefix}.scale2'), dtype=torch.float32, device=device)
            
            # RMSNorm 1
            var = (x ** 2).mean(dim=-1, keepdim=True)
            n1 = x * torch.rsqrt(var + 1e-6) * bn1_w
            
            # QKV projection
            qkv = F.linear(n1, bqkv_w, bqkv_b)
            qkv = qkv.reshape(seq_full, 3, HEADS, HEAD_DIM)
            q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
            
            # QK norm
            var_q = (q ** 2).mean(dim=-1, keepdim=True)
            q = q * torch.rsqrt(var_q + 1e-6)
            var_k = (k ** 2).mean(dim=-1, keepdim=True)
            k = k * torch.rsqrt(var_k + 1e-6)
            
            # RoPE
            cos = cos_sin[:, :24]
            sin = cos_sin[:, 24:]
            q1, q2 = q[:, :, :24], q[:, :, 24:48]
            q[:, :, :24] = q1 * cos.unsqueeze(1) - q2 * sin.unsqueeze(1)
            q[:, :, 24:48] = q2 * cos.unsqueeze(1) + q1 * sin.unsqueeze(1)
            k1, k2 = k[:, :, :24], k[:, :, 24:48]
            k[:, :, :24] = k1 * cos.unsqueeze(1) - k2 * sin.unsqueeze(1)
            k[:, :, 24:48] = k2 * cos.unsqueeze(1) + k1 * sin.unsqueeze(1)
            
            # Attention
            scale = 1.0 / np.sqrt(HEAD_DIM)
            attn = torch.softmax(q @ k.transpose(-2, -1) * scale, dim=-1)
            attn_out = attn @ v
            attn_out = attn_out.reshape(seq_full, -1)
            
            # Output proj
            out = F.linear(attn_out, bout_w, bout_b)
            x = x + s1 * out
            
            # RMSNorm 2
            var = (x ** 2).mean(dim=-1, keepdim=True)
            n2 = x * torch.rsqrt(var + 1e-6) * bn2_w
            
            # FFN
            ff1 = F.linear(n2, bw1_w, bw1_b)
            gate, up = ff1.chunk(2, dim=-1)
            ff2 = F.silu(gate) * up
            ffn_out = F.linear(ff2, bw2_w, bw2_b)
            x = x + s2 * ffn_out
            
            # Free block weights
            del bn1_w, bn2_w, bqkv_w, bqkv_b, bout_w, bout_b
            del bw1_w, bw1_b, bw2_w, bw2_b, s1, s2
            
            if bl % 6 == 0:
                torch.cuda.synchronize()
                t1 = time.time()
                print(f"  Block {bl+1}/{NUM_BLOCKS}: {(t1-t0)/(bl+1):.3f}s/block avg", file=sys.stderr)
    
    torch.cuda.synchronize()
    t1 = time.time()
    print(f"  Total: {t1-t0:.1f}s ({(t1-t0)/NUM_BLOCKS:.3f}s/block)", file=sys.stderr)
    
    # Final norm + proj
    var = (x ** 2).mean(dim=-1, keepdim=True)
    x = x * torch.rsqrt(var + 1e-6) * now_w + nob_w
    output = F.linear(x, pow_w, pob_w)
    output = output[:latents.shape[0]]
    
    out_np = output.cpu().numpy().astype(np.float32)
    print(f"Output: {out_np.shape}, range=[{out_np.min():.4f}, {out_np.max():.4f}]", file=sys.stderr)
    
    with open(output_path, 'wb') as f:
        f.write(struct.pack('ii', *out_np.shape))
        f.write(out_np.tobytes())
    print(f"Saved: {output_path}", file=sys.stderr)

if __name__ == '__main__':
    main()
