#!/usr/bin/env python3
"""Prepare text conditioning for DiT: encoder -> condition_proj -> token_refiner -> save.
Usage: python prep_text_conditioning.py <prompt> <output.f32>
"""
import struct, sys, numpy as np

def main():
    prompt = sys.argv[1] if len(sys.argv) > 1 else "A cinematic scene with a cat in space"
    output_file = sys.argv[2] if len(sys.argv) > 2 else "build/text_conditioned_prepared.f32"
    
    # Step 1: Encode text with Qwen3-VL
    import os
    os.chdir('C:/Users/eman5/WuBuMM')
    
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained('D:/code/Wan2GP/ckpts/Qwen3-VL-32B-Instruct', trust_remote_code=True)
    token_ids = tokenizer.encode(prompt, add_special_tokens=False)
    text_len = len(token_ids)
    print(f"Tokens: {text_len}, ids={token_ids[:5]}...")
    
    # Run the encoder
    import subprocess
    subprocess.run(['python', 'qwen3vl_encoder.py', prompt, 'build/qwen3vl_text_current.f32'], check=True)
    
    # Load raw embeddings [text_len, 5120]
    with open('build/qwen3vl_text_current.f32', 'rb') as f:
        dims = struct.unpack('ii', f.read(8))
        raw_emb = np.frombuffer(f.read(), dtype=np.float32).reshape(dims)
    print(f"Raw embeddings: {raw_emb.shape}")
    
    # Step 2: Apply condition_proj (load from safetensors)
    from safetensors.torch import load_file
    st_path = 'D:/code/Wan2GP/ckpts/MiniMax-H3-FL2VA-pruned_rank8_int8_convrot.safetensors'
    sd = load_file(st_path, device='cpu')
    
    cond_w = sd['condition_proj.weight'].float().numpy()  # [5376, 5120]
    cond_b = sd['condition_proj.bias'].float().numpy()    # [5376]
    
    # Linear projection: [text_len, 5120] -> [text_len, 5376]
    H = 5376
    cond_out = np.zeros((text_len, H), dtype=np.float32)
    for t in range(text_len):
        cond_out[t] = cond_w @ raw_emb[t] + cond_b
    
    print(f"After condition_proj: {cond_out.shape}")
    
    # Step 3: Apply token_refiner (2-layer transformer, all on CPU)
    IH = 7168  # heads * hdim = 56 * 128
    FD = 14336
    HEADS = 56
    HDIM = 128
    
    def rmsnorm(x, w):
        return x / np.sqrt(np.mean(x**2, axis=-1, keepdims=True) + 1e-5) * (1 + w)
    
    def rmsnorm_nw(x):
        return x / np.sqrt(np.mean(x**2, axis=-1, keepdims=True) + 1e-5)
    
    def linear(x, w, b=None):
        out = x @ w.T
        if b is not None:
            out = out + b
        return out
    
    x = cond_out.copy()
    
    for layer in range(2):
        # Load weights
        prefix = f'token_refiner.blocks.{layer}'
        n1 = sd[f'{prefix}.norm1.weight'].float().numpy()
        n2 = sd[f'{prefix}.norm2.weight'].float().numpy()
        qkv_w = sd[f'{prefix}.attn.qkv_proj.weight'].float().numpy()  # [3*IH, H]
        out_w = sd[f'{prefix}.attn.out_proj.weight'].float().numpy()  # [H, IH]
        qn_w = sd[f'{prefix}.attn.q_norm.weight'].float().numpy()     # [HDIM]
        kn_w = sd[f'{prefix}.attn.k_norm.weight'].float().numpy()     # [HDIM]
        fc1_w = sd[f'{prefix}.mlp.fc1.weight'].float().numpy()       # [2*FD, H]
        fc2_w = sd[f'{prefix}.mlp.fc2.weight'].float().numpy()       # [H, FD]
        
        # Self-attention
        h_norm = rmsnorm_nw(x)
        qkv = linear(h_norm, qkv_w)  # [text_len, 3*IH]
        q = qkv[:, :IH].reshape(text_len, HEADS, HDIM)
        k = qkv[:, IH:2*IH].reshape(text_len, HEADS, HDIM)
        v = qkv[:, 2*IH:].reshape(text_len, HEADS, HDIM)
        
        # QK norm
        q = rmsnorm(q, qn_w)
        k = rmsnorm(k, kn_w)
        
        # Attention
        scale = 1.0 / np.sqrt(HDIM)
        attn_out = np.zeros((text_len, HEADS, HDIM), dtype=np.float32)
        for h in range(HEADS):
            scores = q[:, h] @ k[:, h].T * scale  # [text_len, text_len]
            # Causal mask
            mask = np.triu(np.ones((text_len, text_len), dtype=np.float32), k=1) * -1e9
            scores = scores + mask
            # Softmax
            scores = scores - scores.max(axis=-1, keepdims=True)
            exp_s = np.exp(scores)
            weights = exp_s / exp_s.sum(axis=-1, keepdims=True)
            attn_out[:, h] = weights @ v[:, h]
        
        attn_out = attn_out.reshape(text_len, IH)
        attn_out = linear(attn_out, out_w)
        x = x + attn_out
        
        # FFN (SwiGLU)
        h2 = rmsnorm_nw(x)
        fc1 = linear(h2, fc1_w)  # [text_len, 2*FD]
        gate = fc1[:, :FD]
        up = fc1[:, FD:]
        silu = gate / (1 + np.exp(-gate))
        ff_out = linear(silu * up, fc2_w)
        x = x + ff_out
        
        print(f"  Token refiner layer {layer} done")
    
    # Final norm
    fn = sd['token_refiner.final_norm.weight'].float().numpy()
    x = rmsnorm_nw(x)
    
    print(f"Final conditioned embeddings: {x.shape}")
    
    # Save
    with open(output_file, 'wb') as f:
        f.write(struct.pack('ii', x.shape[0], x.shape[1]))
        f.write(x.astype(np.float32).tobytes())
    print(f"Saved: {output_file}")

if __name__ == '__main__':
    main()
