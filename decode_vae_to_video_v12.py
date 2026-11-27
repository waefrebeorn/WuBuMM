#!/usr/bin/env python3
"""Decode VAE output [3136, 3072] to video frames and MP4."""
import struct
import numpy as np
import subprocess
import os
import sys

def main():
    vae_output = sys.argv[1] if len(sys.argv) > 1 else "build/h3_vae_output_v12.bin"
    out_dir = sys.argv[2] if len(sys.argv) > 2 else "build/video_frames_v12"
    mp4_out = sys.argv[3] if len(sys.argv) > 3 else "build/h3_output_v12.mp4"
    
    os.makedirs(out_dir, exist_ok=True)
    
    # Load VAE output [3136, 3072]
    with open(vae_output, 'rb') as f:
        dims = struct.unpack('ii', f.read(8))
        data = np.frombuffer(f.read(), dtype=np.float32).reshape(dims)
    print(f"VAE output: {dims}, range [{data.min():.4f}, {data.max():.4f}]")
    
    num_patches = dims[0]  # 3136
    patch_size = 32
    patch_channels = patch_size * patch_size * 3  # 3072
    
    # Each patch is [32, 32, 3] = 3072 values
    patches = data.reshape(num_patches, patch_size, patch_size, 3)
    
    # Assemble into frames
    # 3136 patches = 7 frames × 448 patches per frame
    # Each frame: 16×28 patches = 512×896 pixels
    latent_t = 7
    latent_h = 16  # patches vertically
    latent_w = 28  # patches horizontally
    patches_per_frame = latent_h * latent_w  # 448
    
    assert num_patches == latent_t * patches_per_frame, f"Expected {latent_t * patches_per_frame}, got {num_patches}"
    
    frames = []
    for t in range(latent_t):
        frame_patches = patches[t * patches_per_frame : (t + 1) * patches_per_frame]
        # Assemble: (16, 28, 32, 32, 3) -> (512, 896, 3)
        frame = frame_patches.reshape(latent_h, latent_w, patch_size, patch_size, 3)
        frame = frame.transpose(0, 2, 1, 3, 4).reshape(latent_h * patch_size, latent_w * patch_size, 3)
        frames.append(frame)
        
        # Save as PNG
        # Normalize to [0, 255]
        img = frame
        # Use same normalization as before: clip to percentiles
        p1, p99 = np.percentile(img, [1, 99])
        img = (img - p1) / (p99 - p1 + 1e-8)
        img = np.clip(img, 0, 1)
        img = (img * 255).astype(np.uint8)
        
        # Save PNG using PIL or raw
        try:
            from PIL import Image
            Image.fromarray(img).save(os.path.join(out_dir, f"frame_{t:04d}.png"))
        except ImportError:
            # Fallback: save raw and convert with ffmpeg later
            img.tofile(os.path.join(out_dir, f"frame_{t:04d}.rgb"))
        
        print(f"  Frame {t}: range [{frame.min():.2f}, {frame.max():.2f}] -> PNG saved")
    
    print(f"Saved {len(frames)} frames to {out_dir}")
    
    # Encode MP4 with ffmpeg
    cmd = [
        "ffmpeg", "-y",
        "-framerate", "8",
        "-i", os.path.join(out_dir, "frame_%04d.png"),
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-crf", "18",
        mp4_out
    ]
    print(f"Encoding: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode == 0:
        print(f"MP4 saved: {mp4_out}")
    else:
        print(f"ffmpeg stderr: {result.stderr[-500:]}")
        print(f"Trying with .rgb fallback...")
        # Fallback: encode from raw RGB
        cmd2 = [
            "ffmpeg", "-y",
            "-framerate", "8",
            "-f", "rawvideo",
            "-pixel_format", "rgb24",
            "-video_size", "896x512",
            "-i", os.path.join(out_dir, "frame_%04d.rgb"),
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-crf", "18",
            mp4_out
        ]
        result2 = subprocess.run(cmd2, capture_output=True, text=True)
        if result2.returncode == 0:
            print(f"MP4 saved (from raw): {mp4_out}")
        else:
            print(f"ffmpeg also failed: {result2.stderr[-500:]}")

if __name__ == "__main__":
    main()
