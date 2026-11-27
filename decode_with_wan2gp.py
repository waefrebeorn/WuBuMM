#!/usr/bin/env python3
"""
decode_with_wan2gp.py — Use Wan2GP's full VAE to decode WuBuMM latents.
Properly handles latents_mean/std normalization and post_quant_conv.
"""
import sys, os, struct
import numpy as np

sys.path.insert(0, r"D:\code\Wan2GP")

import torch
from models.minimax_h3.components.video_autoencoder import AutoencoderKLMiniMaxH3
from safetensors.torch import load_file

def main():
    latent_file = sys.argv[1] if len(sys.argv) > 1 else "build/h3_video_latent_v2.bin"
    output_mp4 = sys.argv[2] if len(sys.argv) > 2 else "build/h3_output_v7_fixed.mp4"
    
    # Load latents from WuBuMM format [C=24, T=7, H_p=16, W_p=28]
    with open(latent_file, 'rb') as f:
        header = struct.unpack('iiii', f.read(16))
        data = np.frombuffer(f.read(), dtype=np.float32)
    
    C, T, H_p, W_p = header  # 24, 7, 16, 28
    latents = data.reshape(C, T, H_p, W_p).copy()
    print(f"Loaded latents: [{C}, {T}, {H_p}, {W_p}]")
    print(f"Range: [{latents.min():.4f}, {latents.max():.4f}]")
    
    # Convert to torch [B=1, C=24, T=7, H=16, W=28]
    latents_torch = torch.from_numpy(latents).unsqueeze(0).float()
    print(f"Latents shape: {latents_torch.shape}")
    
    # Load Wan2GP's VAE
    vae_path = r"D:\code\Wan2GP\ckpts\MiniMax-H3-video_vae_fp16.safetensors"
    print(f"Loading VAE from {vae_path}...")
    
    sd = load_file(vae_path, device="cpu")
    
    # Extract latents_mean and latents_std
    latents_mean = sd['latents_mean'].numpy()
    latents_std = sd['latents_std'].numpy()
    print(f"latents_mean: {latents_mean[:5]}...")
    print(f"latents_std: {latents_std[:5]}...")
    
    # Denormalize latents: latent * std + mean
    # latents_torch is [1, 24, 7, 16, 28]
    # latents_mean/std are [24]
    mean_t = torch.from_numpy(latents_mean).reshape(1, 24, 1, 1, 1).float()
    std_t = torch.from_numpy(latents_std).reshape(1, 24, 1, 1, 1).float()
    latents_denorm = latents_torch * std_t + mean_t
    print(f"Denormalized range: [{latents_denorm.min():.4f}, {latents_denorm.max():.4f}]")
    
    # Create VAE with correct config
    vae = AutoencoderKLMiniMaxH3(
        in_channels=3,
        out_channels=3,
        latent_channels=24,
        block_out_channels=(128, 256, 256, 512, 512, 1024),
        layers_per_block=2,
        spatial_downsample_factors=(2, 2, 2, 2, 1, 1),
        temporal_downsample_factors=(1, 2, 2, 1, 1, 1),
        norm_num_groups=32,
        decoder_num_layers=36,
        decoder_num_attention_heads=32,
        decoder_attention_head_dim=64,
        decoder_num_register_tokens=4,
        decoder_ffn_mult=4,
        decoder_rope_theta=100.0,
        decoder_rope_dim_ratio=0.75,
        latents_mean=tuple(latents_mean.tolist()),
        latents_std=tuple(latents_std.tolist()),
    )
    
    # Load weights
    missing, unexpected = vae.load_state_dict(sd, strict=False)
    print(f"Loaded VAE: missing={len(missing)}, unexpected={len(unexpected)}")
    if missing:
        print(f"  Missing keys: {missing[:10]}")
    if unexpected:
        print(f"  Unexpected keys: {unexpected[:10]}")
    
    vae = vae.to("cuda").eval()
    print("VAE loaded on GPU")
    
    # Decode
    print("Decoding...")
    with torch.no_grad():
        latents_cuda = latents_denorm.cuda()  # float32, VAE handles mixed precision internally
        decoded = vae.decode(latents_cuda)
    
    frames = decoded.sample
    print(f"Decoded: {frames.shape}")
    
    # Convert to uint8
    # The VAE uses ImageNet normalization: output = sample * imagenet_std + imagenet_mean
    # imagenet_mean = (0.485, 0.456, 0.406), imagenet_std = (0.229, 0.224, 0.225)
    imagenet_mean = torch.tensor([0.485, 0.456, 0.406], device=frames.device).reshape(1, 3, 1, 1, 1)
    imagenet_std = torch.tensor([0.229, 0.224, 0.225], device=frames.device).reshape(1, 3, 1, 1, 1)
    
    frames = frames.float() * imagenet_std + imagenet_mean
    frames = frames.clamp(0, 1)
    
    # frames: [B, C, T, H, W] -> [T, H, W, C]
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
        size = os.path.getsize(output_mp4)
        print(f"Video saved: {output_mp4} ({size/1024:.1f} KB)")
    else:
        print(f"ffmpeg failed: {proc.returncode}")

if __name__ == "__main__":
    main()
