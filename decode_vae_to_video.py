#!/usr/bin/env python3
"""
decode_vae_to_video.py — Convert VAE output [3136, 3072] to MP4 video.
VAE output is ImageNet-normalized RGB.

Wan2GP output format: [B, C, T*patch_t, H*ps, W*ps] = [1, 3, 28, 256, 448]
where patch_t=4, patch_size=16.

So 3072 = 3 * 4 * 16 * 16 = C * patch_t * patch_size * patch_size

Latent: [1, 24, 7, 16, 28] -> Output: [1, 3, 28, 256, 448]
- 7 temporal latents × patch_t=4 = 28 frames
- 16 spatial H × patch_size=16 = 256 height
- 28 spatial W × patch_size=16 = 448 width
"""
import struct, numpy as np, subprocess, os, sys

def main():
    vae_output_file = sys.argv[1] if len(sys.argv) > 1 else r"C:\Users\eman5\WuBuMM\build\h3_vae_output_v3.bin"
    output_mp4 = sys.argv[2] if len(sys.argv) > 2 else r"C:\Users\eman5\WuBuMM\build\h3_output_v9.mp4"

    # Load VAE output
    with open(vae_output_file, 'rb') as f:
        dims = struct.unpack('ii', f.read(8))
        vae_data = np.frombuffer(f.read(), dtype=np.float32).reshape(dims[0], dims[1])
    print(f"VAE output: shape={vae_data.shape}, range=[{vae_data.min():.4f}, {vae_data.max():.4f}]")

    num_patches, C = vae_data.shape  # 3136, 3072
    assert C == 3072

    # Wan2GP: patch_size_t=4, patch_size=16
    patch_size_t = 4
    patch_size = 16
    out_channels = 3
    assert C == out_channels * patch_size_t * patch_size * patch_size

    # Latent dimensions: T=7, H=16, W=28
    latent_t, latent_h, latent_w = 7, 16, 28
    assert num_patches == latent_t * latent_h * latent_w

    # Output dimensions
    out_t = latent_t * patch_size_t  # 28
    out_h = latent_h * patch_size     # 256
    out_w = latent_w * patch_size     # 448

    # Reshape: [num_patches, C] -> [latent_t, latent_h, latent_w, out_channels, patch_size_t, patch_size, patch_size]
    # Each token produces a (patch_size_t, patch_size, patch_size) block
    output = vae_data.reshape(latent_t, latent_h, latent_w, out_channels, patch_size_t, patch_size, patch_size)

    # Permute to: [out_channels, out_t, out_h, out_w]
    # From [T, H, W, C, pt, ph, pw] -> [C, T*pt, H*ph, W*pw]
    output = output.transpose(3, 0, 4, 1, 5, 2, 6).reshape(out_channels, out_t, out_h, out_w)

    print(f"Video: {out_t} frames at {out_h}x{out_w}")

    # ImageNet denormalization: pixel = sample * std + mean
    imagenet_mean = np.array([0.485, 0.456, 0.406]).reshape(3, 1, 1, 1)
    imagenet_std = np.array([0.229, 0.224, 0.225]).reshape(3, 1, 1, 1)

    # Convert to [T, H, W, C] for encoding
    output = output.transpose(1, 2, 3, 0)  # [T, H, W, C]

    # Denormalize
    output = output * imagenet_std.transpose(1, 2, 3, 0) + imagenet_mean.transpose(1, 2, 3, 0)
    output = np.clip(output, 0, 1)
    output = (output * 255).astype(np.uint8)

    # Encode MP4
    cmd = [
        'ffmpeg', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
        '-s', f'{out_w}x{out_h}', '-r', '24', '-i', 'pipe:0',
        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '18',
        output_mp4
    ]

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for frame_idx in range(out_t):
        proc.stdin.write(output[frame_idx].tobytes())
    proc.stdin.close()
    proc.wait()

    if proc.returncode == 0:
        size_kb = os.path.getsize(output_mp4) / 1024
        print(f"Video saved: {output_mp4} ({size_kb:.1f} KB)")
    else:
        print(f"ffmpeg failed: {proc.returncode}")

if __name__ == "__main__":
    main()
