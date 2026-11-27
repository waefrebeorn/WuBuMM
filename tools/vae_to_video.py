#!/usr/bin/env python3
"""Convert VAE decoder output [3136, 3072] to MP4 video.

Wan2GP pipeline:
  1. VAE decoder outputs [num_patches, C*pt*ph*pw] = [3136, 3072]
  2. Unpatchify: view as [T, H, W, C, pt, ph, pw] -> permute -> [C, T*pt, H*ph, W*pw]
  3. ImageNet denormalization: pixels = vae_out * IMAGENET_STD + IMAGENET_MEAN
  4. Clamp to [0, 1], scale to [0, 255]

With MiniMax-H3 VAE:
  - patch_size = 16 (spatial)
  - patch_size_t = 4 (temporal)
  - Output: [C=3, T*4=28, H*16=256, W*16=448]
"""
import struct
import numpy as np
import subprocess
import os
import sys

# ImageNet normalization stats (from Wan2GP video_vae.py)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# VAE output parameters
PATCH_SIZE = 16       # spatial patch size
PATCH_SIZE_T = 4      # temporal patch size
CHANNELS = 3

def read_vae_output(path):
    with open(path, 'rb') as f:
        dims = struct.unpack('ii', f.read(8))
        data = np.frombuffer(f.read(), dtype=np.float32).reshape(dims[0], dims[1])
    return dims, data

def vae_output_to_video(input_path, output_path, fps=24):
    dims, data = read_vae_output(input_path)
    print(f"VAE output: shape={dims}, range=[{data.min():.4f}, {data.max():.4f}]")
    
    num_patches = dims[0]  # 3136
    patch_dim = dims[1]     # 3072
    
    assert patch_dim == CHANNELS * PATCH_SIZE_T * PATCH_SIZE * PATCH_SIZE, \
        f"Expected {CHANNELS*PATCH_SIZE_T*PATCH_SIZE*PATCH_SIZE}, got {patch_dim}"
    
    # Latent dimensions
    # num_patches = T * H * W = 7 * 16 * 28 = 3136
    latent_t = 7
    latent_h = 16
    latent_w = 28
    assert num_patches == latent_t * latent_h * latent_w
    
    # Output dimensions
    out_t = latent_t * PATCH_SIZE_T   # 28
    out_h = latent_h * PATCH_SIZE     # 256
    out_w = latent_w * PATCH_SIZE     # 448
    
    print(f"Unpatchify: [{num_patches}, {patch_dim}] -> [1, {CHANNELS}, {out_t}, {out_h}, {out_w}]")
    
    # Unpatchify following Wan2GP:
    # data is [num_patches, C*pt*ph*pw]
    # Reshape to [T, H, W, C, pt, ph, pw]
    # Permute to [C, T, pt, H, ph, W, pw]
    # Reshape to [C, T*pt, H*ph, W*pw]
    
    # Step 1: reshape to [T, H, W, C, pt, ph, pw]
    T, H, W = latent_t, latent_h, latent_w
    pt, ph, pw = PATCH_SIZE_T, PATCH_SIZE, PATCH_SIZE
    
    # data[i] where i = t*H*W + h*W + w
    # Each patch has C*pt*ph*pw values ordered as: for c, for r, for p, for q
    patches = data.reshape(T, H, W, CHANNELS, pt, ph, pw)
    
    # Step 2: permute to [C, T, pt, H, ph, W, pw]
    video = patches.transpose(3, 0, 4, 1, 5, 2, 6)  # [C, T, pt, H, ph, W, pw]
    
    # Step 3: reshape to [C, T*pt, H*ph, W*pw]
    video = video.reshape(CHANNELS, T*pt, H*ph, W*pw)
    
    print(f"After unpatchify: range=[{video.min():.4f}, {video.max():.4f}]")
    
    # ImageNet denormalization: pixels = vae_out * pixel_std + pixel_mean
    for c in range(CHANNELS):
        video[c] = video[c] * IMAGENET_STD[c] + IMAGENET_MEAN[c]
    
    print(f"After ImageNet denorm: range=[{video.min():.4f}, {video.max():.4f}]")
    
    # Clamp to [0, 1]
    video = np.clip(video, 0.0, 1.0)
    print(f"After clamp [0,1]: range=[{video.min():.4f}, {video.max():.4f}]")
    
    # Scale to [0, 255]
    video = (video * 255.0).astype(np.uint8)
    
    # Transpose to (T, H, W, C) for ffmpeg
    frames = video.transpose(1, 2, 3, 0)  # (T, H, W, C)
    
    print(f"Video: {frames.shape}, range=[{frames.min()}, {frames.max()}]")
    
    # Write raw frames to ffmpeg
    ffmpeg_cmd = [
        'ffmpeg', '-y',
        '-f', 'rawvideo',
        '-vcodec', 'rawvideo',
        '-s', f'{out_w}x{out_h}',
        '-pix_fmt', 'rgb24',
        '-r', str(fps),
        '-i', 'pipe:0',
        '-c:v', 'libx264',
        '-pix_fmt', 'yuv420p',
        '-preset', 'fast',
        '-crf', '18',
        '-an',
        output_path
    ]
    
    print(f"Encoding: {' '.join(ffmpeg_cmd)}")
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE)
    proc.stdin.write(frames.tobytes())
    proc.stdin.close()
    proc.wait()
    
    if proc.returncode == 0:
        size_mb = os.path.getsize(output_path) / (1024*1024)
        print(f"OK: {output_path} ({size_mb:.1f} MB)")
    else:
        print(f"FAIL: ffmpeg returned {proc.returncode}")

if __name__ == '__main__':
    input_path = sys.argv[1] if len(sys.argv) > 1 else r'C:\Users\eman5\WuBuMM\build\h3_vae_output_v2.bin'
    output_path = sys.argv[2] if len(sys.argv) > 2 else r'C:\Users\eman5\WuBuMM\build\h3_final_video.mp4'
    fps = int(sys.argv[3]) if len(sys.argv) > 3 else 24
    
    vae_output_to_video(input_path, output_path, fps)
