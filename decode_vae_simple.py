#!/usr/bin/env python3
"""
decode_vae_simple.py — Use Wan2GP's VAE to decode WuBuMM latents.
The VAE handles all normalization internally.
"""
import sys, os, struct
import numpy as np
sys.path.insert(0, r"D:\code\Wan2GP")

import torch
from safetensors.torch import load_file

# Set up Wan2GP attention backend
from mmgp import offload
offload.shared_state["_attention"] = "sdpa"

from models.minimax_h3.components.video_autoencoder import AutoencoderKLMiniMaxH3

def main():
    latent_file = sys.argv[1] if len(sys.argv) > 1 else "build/h3_video_latent_v2.bin"
    output_mp4 = sys.argv[2] if len(sys.argv) > 2 else "build/h3_output_v7_fixed.mp4"
    
    # Load latents [C=24, T=7, H=16, W=28]
    with open(latent_file, 'rb') as f:
        header = struct.unpack('iiii', f.read(16))
        data = np.frombuffer(f.read(), dtype=np.float32)
    
    C, T, H_p, W_p = header
    latents = data.reshape(C, T, H_p, W_p).copy()
    print(f"Loaded latents: [{C}, {T}, {H_p}, {W_p}]")
    print(f"Range: [{latents.min():.4f}, {latents.max():.4f}]")
    
    # [B=1, C=24, T=7, H=16, W=28]
    latents_torch = torch.from_numpy(latents).unsqueeze(0).float()
    
    # Load VAE
    vae_path = r"D:\code\Wan2GP\ckpts\MiniMax-H3-video_vae_fp16.safetensors"
    print(f"Loading VAE...")
    sd = load_file(vae_path, device="cpu")
    
    latents_mean = sd['latents_mean'].tolist()
    latents_std = sd['latents_std'].tolist()
    
    vae = AutoencoderKLMiniMaxH3(
        in_channels=3,
        out_channels=3,
        latent_channels=24,
        block_out_channels=(128, 256, 256, 512, 512, 1024),
        layers_per_block=2,
        spatial_downsample_factors=(2, 2, 2, 2, 1, 1),
        temporal_downsample_factors=(1, 2, 2, 1, 1, 1),
        decoder_num_layers=36,
        decoder_num_attention_heads=32,
        decoder_num_register_tokens=4,
        decoder_ffn_mult=4,
        latents_mean=latents_mean,
        latents_std=latents_std,
    )
    
    missing, unexpected = vae.load_state_dict(sd, strict=False)
    print(f"Loaded VAE: missing={len(missing)}, unexpected={len(unexpected)}")
    
    vae = vae.to("cuda").eval()
    print("VAE on GPU")
    
    # Decode — VAE handles latents_mean/std and post_quant_conv internally
    print("Decoding...")
    with torch.no_grad():
        decoded = vae.decode(latents_torch.cuda())
    
    frames = decoded.sample
    print(f"Decoded: {frames.shape}")
    
    # ImageNet denormalization
    imagenet_mean = torch.tensor([0.485, 0.456, 0.406], device=frames.device).reshape(1, 3, 1, 1, 1)
    imagenet_std = torch.tensor([0.229, 0.224, 0.225], device=frames.device).reshape(1, 3, 1, 1, 1)
    frames = frames.float() * imagenet_std + imagenet_mean
    frames = frames.clamp(0, 1)
    
    frames_np = frames[0].cpu().numpy()
    frames_np = (frames_np * 255).astype(np.uint8)
    frames_np = frames_np.transpose(1, 2, 3, 0)  # [T, H, W, C]
    
    T_out, H_out, W_out, C_out = frames_np.shape
    print(f"Video: {T_out} frames at {H_out}x{W_out}")
    
    # Encode MP4
    import subprocess
    cmd = [
        'ffmpeg', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
        '-s', f'{W_out}x{H_out}', '-r', '24', '-i', 'pipe:0',
        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '18',
        output_mp4
    ]
    
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for t in range(T_out):
        proc.stdin.write(frames_np[t].tobytes())
    proc.stdin.close()
    proc.wait()
    
    if proc.returncode == 0:
        print(f"Video saved: {output_mp4} ({os.path.getsize(output_mp4)/1024:.1f} KB)")
    else:
        print(f"ffmpeg failed: {proc.returncode}")

if __name__ == "__main__":
    main()
