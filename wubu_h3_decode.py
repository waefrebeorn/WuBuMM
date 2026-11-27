#!/usr/bin/env python3
"""
wubu_h3_decode.py — Decode WuBuMM latents using Wan2GP's VAE.
Run in Wan2GP venv: D:/code/Wan2GP/.venv_win/Scripts/python.exe wubu_h3_decode.py
"""
import sys
import os
import struct
import numpy as np
import torch

sys.path.insert(0, r"D:\code\Wan2GP")

def load_latents(path):
    """Load latents from WuBuMM binary format."""
    with open(path, 'rb') as f:
        T, H, W, C = struct.unpack('iiii', f.read(16))
        n = T * H * W * C
        data = np.frombuffer(f.read(4 * n), dtype=np.float32).copy()
    
    # [T, H, W, C] -> [1, C, T, H, W]
    latents = data.reshape(T, H, W, C).transpose(0, 3, 1, 2)
    return torch.from_numpy(latents).unsqueeze(0).float(), (T, H, W, C)

def main():
    latent_path = sys.argv[1] if len(sys.argv) > 1 else "build/h3_latents.bin"
    
    latents, (T, H, W, C) = load_latents(latent_path)
    print(f"Loaded latents: {latents.shape} (T={T}, H={H}, W={W}, C={C})")
    
    # Initialize Wan2GP's attention system
    from mmgp import offload
    from shared.attention import attention_shared_state
    
    # Set the attention mode (required before any attention operation)
    with attention_shared_state("sdpa"):
        # Load VAE using Wan2GP's infrastructure
        from models.minimax_h3.minimax_h3_main import _load_video_vae
        
        vae_path = r"D:\code\Wan2GP\ckpts\MiniMax-H3-video_vae_fp16.safetensors"
        print(f"Loading VAE...")
        vae = _load_video_vae(vae_path, torch.float16, False)
        vae = vae.to("cuda")
        print(f"VAE loaded on GPU")
        
        # Decode
        latents_gpu = latents.half().to("cuda")
        print(f"Decoding {latents_gpu.shape}...")
        
        with torch.no_grad():
            decoded = vae.decode(latents_gpu)
        
        if isinstance(decoded, tuple):
            decoded = decoded[0]
        
        print(f"Decoded: {decoded.shape}")
        
        # Save as numpy for inspection
        frames = decoded.cpu().float().numpy()
        np.save("build/h3_decoded_frames.npy", frames)
        print(f"Frames saved: build/h3_decoded_frames.npy shape={frames.shape}")
        
        # Try to save as video
        try:
            import subprocess
            f = frames[0].transpose(1, 2, 3, 0)  # [T, H, W, C]
            T, H, W, C = f.shape
            f = ((f - f.min()) / (f.max() - f.min()) * 255).astype(np.uint8)
            
            cmd = [
                'ffmpeg', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                '-s', f'{W}x{H}', '-r', '24', '-i', 'pipe:0',
                '-c:v', 'libx264', '-pix_fmt', 'yuv420p', 'build/h3_output.mp4'
            ]
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
            for t in range(T):
                proc.stdin.write(f[t, :, :, :3].tobytes())
            proc.stdin.close()
            proc.wait()
            print(f"Video saved: build/h3_output.mp4")
        except Exception as e:
            print(f"Video save failed: {e}")

if __name__ == "__main__":
    main()
