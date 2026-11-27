#!/usr/bin/env python3
"""
vae_decode_reference.py — Decode H3 latents using the reference DiffSynth VAE.
"""
import sys, struct, numpy as np, torch, os, sys

# Add reference to path
sys.path.insert(0, 'C:/Users/eman5/WuBuMM/reference/DiffSynth-Studio')

def main():
    latents_file = "build/h3_vk2_video_latents.bin"
    output_file = "build/h3_video_frames.npy"
    
    # Load latents [72, 96]
    with open(latents_file, 'rb') as f:
        rows, cols = struct.unpack('ii', f.read(8))
        latents = np.frombuffer(f.read(), dtype=np.float32).reshape(rows, cols)
    print(f"Loaded latents: {latents.shape}, range=[{latents.min():.4f}, {latents.max():.4f}]")
    
    # Convert to torch
    latents_t = torch.from_numpy(latents).float()
    
    # Import VAE
    from diffsynth.models.minimax_h3_video_vae import MiniMaxH3VideoVAE
    
    # Load VAE model
    vae_path = "D:/code/Wan2GP/ckpts/MiniMax-H3-video_vae_fp16.safetensors"
    print(f"Loading VAE from {vae_path}...")
    
    vae = MiniMaxH3VideoVAE()
    vae.load_state_dict(torch.load(vae_path, map_location='cpu'))
    vae.eval()
    
    # Decode
    print("Decoding...")
    with torch.no_grad():
        # The VAE expects [B, 24, T, H, W] format
        # We have [72, 96] which is [rows, channels*patch]
        # Need to unpatchify first
        
        # For T=1, H=12, W=24: rows = 1 * 6 * 12 = 72
        T, H, W = 1, 12, 24
        pt, ph, pw = 1, 2, 2
        t, h, w = T // pt, H // ph, W // pw
        
        # Reshape to [batch, t, h, w, channels, pt, ph, pw]
        packed = latents_t.reshape(-1, t, h, w, 24, pt, ph, pw)
        # Einsum: nthwcrpq -> nctrhpwq
        latent = torch.einsum('nthwcrpq->nctrhpwq', packed)
        # Reshape to [batch, 24, T, H, W]
        video_latent = latent.reshape(-1, 24, T, H, W)
        
        print(f"Video latent shape: {video_latent.shape}")
        
        # Decode
        video = vae.decode(video_latent)
        print(f"Video shape: {video.shape}")
        
        # Save
        np.save(output_file, video.numpy())
        print(f"Saved to {output_file}")

if __name__ == '__main__':
    main()
