#!/usr/bin/env python3
"""
wubu_h3_vae_decode.py — Decode WuBuMM latents to video using Wan2GP's VAE.
Run this in the Wan2GP venv.

Usage:
    D:/code/Wan2GP/.venv_win/Scripts/python.exe wubu_h3_vae_decode.py build/h3_latents.bin output.mp4
"""
import sys
import os
import struct
import numpy as np
import torch

# Add Wan2GP to path
sys.path.insert(0, r"D:\code\Wan2GP")

def load_latents(path):
    """Load latents from WuBuMM binary format."""
    with open(path, 'rb') as f:
        T, H, W, C = struct.unpack('iiii', f.read(16))
        data = np.frombuffer(f.read(), dtype=np.float32)
    
    # Reshape to [T, H, W, C]
    latents = data.reshape(T, H, W, C)
    print(f"Loaded latents: [{T}, {H}, {W}, {C}]")
    
    # Convert to torch tensor [1, C, T, H, W]
    latents_torch = torch.from_numpy(latents).permute(0, 3, 1, 2).unsqueeze(0)
    return latents_torch, (T, H, W, C)

def decode_with_wan2gp(latents, shape):
    """Decode latents to video frames using Wan2GP's VAE."""
    T, H, W, C = shape
    
    # Load VAE
    vae_path = r"D:\code\Wan2GP\ckpts\MiniMax-H3-video_vae_fp16.safetensors"
    if not os.path.exists(vae_path):
        vae_path = r"D:\code\Wan2GP\ckpts\minimax_h3\MiniMax-H3-video_vae_fp16.safetensors"
    
    print(f"Loading VAE from {vae_path}...")
    
    # Try to load the VAE using diffusers
    try:
        from diffusers import AutoencoderKL
        vae = AutoencoderKL.from_single_file(vae_path, torch_dtype=torch.float16)
        vae = vae.to("cuda")
        print("VAE loaded on GPU")
    except Exception as e:
        print(f"Error loading VAE: {e}")
        print("Trying alternative method...")
        return None
    
    # Decode
    latents = latents.half().to("cuda")
    
    print(f"Decoding latents: {latents.shape}")
    with torch.no_grad():
        decoded = vae.decode(latents).sample
    
    print(f"Decoded: {decoded.shape}")
    
    # Convert to uint8 frames
    frames = (decoded[0].clamp(-1, 1) + 1) / 2 * 255
    frames = frames.byte().cpu()
    
    return frames

def save_video(frames, output_path, fps=24):
    """Save frames as video."""
    import subprocess
    
    # frames: [C, T, H, W] -> [T, H, W, C]
    frames = frames.permute(1, 2, 3, 0).numpy()
    T, H, W, C = frames.shape
    
    print(f"Saving {T} frames at {H}x{W}...")
    
    # Use ffmpeg
    cmd = [
        'ffmpeg', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
        '-s', f'{W}x{H}', '-r', str(fps), '-i', 'pipe:0',
        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '23',
        output_path
    ]
    
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for t in range(T):
        proc.stdin.write(frames[t].tobytes())
    proc.stdin.close()
    proc.wait()
    
    print(f"Video saved: {output_path}")

if __name__ == "__main__":
    latent_path = sys.argv[1] if len(sys.argv) > 1 else "build/h3_latents.bin"
    output_path = sys.argv[2] if len(sys.argv) > 2 else "build/h3_output.mp4"
    
    latents, shape = load_latents(latent_path)
    frames = decode_with_wan2gp(latents, shape)
    
    if frames is not None:
        save_video(frames, output_path)
    else:
        print("VAE decode failed. Latents saved for manual decode.")
