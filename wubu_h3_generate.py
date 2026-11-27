#!/usr/bin/env python3
"""
wubu_h3_generate.py — End-to-end H3 video generation.
Uses WuBuMM C11 engine for denoising. Saves latents for VAE decode.
No numpy dependency — uses only ctypes + struct.
"""
import ctypes
import time
import random
import os
import struct

# Load WuBuMM DLL
lib = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'build', 'wubumm_h3.dll'))

def h3_denoise(latents_list, tokens, hidden=5376, num_steps=4):
    """Run denoising loop. Returns (list, out_dim)."""
    lib.h3_init(ctypes.c_char_p(b'build/h3_q8_weights'))
    
    n = tokens * hidden
    latents_ct = (ctypes.c_float * n)(*latents_list)
    out_dim = ctypes.c_int(0)
    
    t0 = time.time()
    lib.h3_denoise(latents_ct, tokens, hidden, num_steps,
                   ctypes.c_float(14.6), ctypes.c_float(0.01),
                   ctypes.byref(out_dim))
    t1 = time.time()
    print(f"Denoising: {t1-t0:.3f}s")
    
    out_val = out_dim.value
    result = [latents_ct[i] for i in range(tokens * out_val)]
    return result, out_val

def save_latents_raw(latents, tokens, out_dim, T, H, W, output_path):
    """Save latents as raw binary [T, H*2, W*2, 24] for VAE decode."""
    # Unpatchify: [tokens, 96] -> [T, H, W, 96] -> [T, H*2, W*2, 24]
    patch_t, patch_h, patch_w = 1, 2, 2
    out_T = T * patch_t
    out_H = H * patch_h
    out_W = W * patch_w
    channels = out_dim // (patch_t * patch_h * patch_w)  # 96 / 4 = 24
    
    # Reshape and unpatchify
    # [T, H, W, 24, 1, 2, 2] -> [T, 1, H, 2, W, 2, 24] -> [out_T, out_H, out_W, channels]
    output = []
    for t in range(T):
        for pt in range(patch_t):
            for h in range(H):
                for ph in range(patch_h):
                    for w in range(W):
                        for pw in range(patch_w):
                            # Get the 96 values for this token
                            token_idx = (t * H * W + h * W + w)
                            val_idx = token_idx * out_dim
                            # Extract the specific patch value
                            # Layout: [c, pt, ph, pw] -> index = c*4 + pt*4 + ph*2 + pw
                            for c in range(channels):
                                idx = val_idx + c * (patch_t * patch_h * patch_w) + pt * (patch_h * patch_w) + ph * patch_w + pw
                                output.append(latents[idx])
    
    # Save as raw float32 binary
    with open(output_path, 'wb') as f:
        f.write(struct.pack('iiii', out_T, out_H, out_W, channels))
        f.write(struct.pack(f'{len(output)}f', *output))
    
    print(f"Latents saved: {output_path} [{out_T}, {out_H}, {out_W}, {channels}] = {len(output)} floats")
    return out_T, out_H, out_W, channels

if __name__ == "__main__":
    # Small test: 4 tokens (2x2 spatial, 1 temporal)
    tokens = 4
    hidden = 5376
    
    # Random noise
    random.seed(42)
    latents = [random.gauss(0, 1) * 14.6 for _ in range(tokens * hidden)]
    
    print(f"=== WuBuMM H3 Pipeline ===")
    print(f"Tokens: {tokens}, Hidden: {hidden}")
    
    # Denoise
    result, out_dim = h3_denoise(latents, tokens, hidden, num_steps=4)
    
    print(f"Output: [{tokens}, {out_dim}]")
    print(f"First 8: {[f'{v:.3f}' for v in result[:8]]}")
    
    # Save for VAE decode
    # For 4 tokens: T=1, H=2, W=2
    save_latents_raw(result, tokens, out_dim, 1, 2, 2, "build/h3_latents.bin")
    
    lib.h3_cleanup()
    print("Done!")
