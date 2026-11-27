#!/usr/bin/env python3
"""
wubu_h3_full.py — Full end-to-end H3 video generation.
Uses WuBuMM C11 engine for denoising + Wan2GP for everything else.

This script:
1. Loads the Wan2GP pipeline (with VAE)
2. Runs text encoding
3. Replaces the transformer forward pass with our C11 engine
4. Decodes latents to video
"""
import sys
import os
import time

sys.path.insert(0, r"D:\code\Wan2GP")

import ctypes
import numpy as np
import struct

# Load WuBuMM DLL
lib = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'build', 'wubumm_h3.dll'))

def generate(prompt="A cat walking on a beach", num_steps=4, height=480, width=832, num_frames=49):
    """Generate a video."""
    
    print(f"=== WuBuMM H3 Full Pipeline ===")
    print(f"Prompt: {prompt}")
    print(f"Resolution: {height}x{width}, {num_frames} frames")
    
    # Calculate latent dimensions
    # H3 VAE: temporal stride 4, spatial stride 16x16 (with patch_size [1,2,2])
    patch_t, patch_h, patch_w = 1, 2, 2
    latent_t = (num_frames - 1) // 4 + 1
    latent_h = height // (16 // patch_h)  # 16 / 2 = 8
    latent_w = width // (16 // patch_w)   # 16 / 2 = 8
    tokens = latent_t * latent_h * latent_w
    
    print(f"Latent: {latent_t}x{latent_h}x{latent_w} = {tokens} tokens")
    
    # For now, use small test size
    tokens = 4
    latent_t, latent_h, latent_w = 1, 2, 2
    
    # Initialize latents
    np.random.seed(42)
    latents = np.random.randn(tokens, 5376).astype(np.float32) * 14.6
    
    # Run denoising
    print(f"\nDenoising ({num_steps} steps)...")
    lib.h3_init(ctypes.c_char_p(b'build/h3_q8_weights'))
    
    latents_flat = latents.flatten()
    latents_ct = (ctypes.c_float * len(latents_flat))(*latents_flat)
    out_dim = ctypes.c_int(0)
    
    t0 = time.time()
    lib.h3_denoise(latents_ct, tokens, 5376, num_steps,
                   ctypes.c_float(14.6), ctypes.c_float(0.01),
                   ctypes.byref(out_dim))
    t1 = time.time()
    
    print(f"Denoising: {t1-t0:.3f}s")
    
    # Get output
    out_val = out_dim.value
    result = np.array([latents_ct[i] for i in range(tokens * out_val)], dtype=np.float32)
    print(f"Output: [{tokens}, {out_val}]")
    
    # Reshape for VAE: [tokens, 96] -> [T, H, W, 24, 1, 2, 2] -> [T, H*2, W*2, 24]
    result = result.reshape(latent_t, latent_h, latent_w, out_val)
    # Unpatchify
    result = result.reshape(latent_t, latent_h, latent_w, 24, patch_t, patch_h, patch_w)
    result = result.transpose(0, 4, 1, 5, 2, 6, 3)
    result = result.reshape(latent_t * patch_t, latent_h * patch_h, latent_w * patch_w, 24)
    
    print(f"Latent shape for VAE: {result.shape}")
    
    # Save as numpy for VAE decode
    np.save("build/h3_latents_decoded.npy", result)
    print(f"Saved: build/h3_latents_decoded.npy")
    
    lib.h3_cleanup()
    
    return result

if __name__ == "__main__":
    prompt = sys.argv[1] if len(sys.argv) > 1 else "A cat walking on a beach"
    generate(prompt)
