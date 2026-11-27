#!/usr/bin/env python3
"""
decode_vae_output.py — Convert VAE output [seq, 3072] to video frames.
Applies ImageNet denormalization and arranges patches into frames.
"""
import struct, numpy as np, subprocess, os, sys

def main():
    vae_output_file = sys.argv[1] if len(sys.argv) > 1 else "build/h3_vae_output_v2.bin"
    output_mp4 = sys.argv[2] if len(sys.argv) > 2 else "build/h3_output_v7_fixed.mp4"
    
    # Load VAE output
    with open(vae_output_file, 'rb') as f:
        dims = struct.unpack('ii', f.read(8))
        vae_data = np.frombuffer(f.read(), dtype=np.float32).reshape(dims[0], dims[1])
    print(f"VAE output: shape={vae_data.shape}, range=[{vae_data.min():.4f}, {vae_data.max():.4f}]")
    
    seq, C = vae_data.shape  # 3136, 3072
    assert C == 3072
    
    # Each row = one RGB patch of 32x32
    patch_size = 32
    patches = vae_data.reshape(seq, 3, patch_size, patch_size)
    
    # Layout: T=7, H_p=16, W_p=28
    T, H_p, W_p = 7, 16, 28
    assert T * H_p * W_p == seq
    
    H = H_p * patch_size  # 512
    W = W_p * patch_size  # 896
    
    # Arrange patches into frames
    frames = []
    for t in range(T):
        frame = np.zeros((H, W, 3), dtype=np.float32)
        for i in range(H_p):
            for j in range(W_p):
                idx = t * (H_p * W_p) + i * W_p + j
                frame[i*patch_size:(i+1)*patch_size, j*patch_size:(j+1)*patch_size, :] = \
                    patches[idx].transpose(1, 2, 0)
        frames.append(frame)
    
    # ImageNet denormalization: pixel = sample * std + mean
    imagenet_mean = np.array([0.485, 0.456, 0.406])
    imagenet_std = np.array([0.229, 0.224, 0.225])
    
    frames_uint8 = []
    for frame in frames:
        # Denormalize
        img = frame * imagenet_std + imagenet_mean
        # Clamp to [0, 1] then convert to uint8
        img = np.clip(img, 0, 1)
        img = (img * 255).astype(np.uint8)
        frames_uint8.append(img)
    
    print(f"Video: {len(frames_uint8)} frames at {H}x{W}")
    
    # Encode MP4
    cmd = [
        'ffmpeg', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
        '-s', f'{W}x{H}', '-r', '24', '-i', 'pipe:0',
        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '18',
        output_mp4
    ]
    
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for frame in frames_uint8:
        proc.stdin.write(frame.tobytes())
    proc.stdin.close()
    proc.wait()
    
    if proc.returncode == 0:
        print(f"Video saved: {output_mp4} ({os.path.getsize(output_mp4)/1024:.1f} KB)")
    else:
        print(f"ffmpeg failed: {proc.returncode}")
        # Save as PNGs
        os.makedirs("build/video_frames_v7", exist_ok=True)
        from PIL import Image
        for i, frame in enumerate(frames_uint8):
            Image.fromarray(frame).save(f"build/video_frames_v7/frame_{i:04d}.png")
        print(f"Saved frames as PNGs")

if __name__ == "__main__":
    main()
