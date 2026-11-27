#!/usr/bin/env python3
"""Decode VAE output [3136, 3072] (planar R/G/B) to video frames and MP4."""
import struct, numpy as np, subprocess, os, sys

def main():
    vae_output = sys.argv[1] if len(sys.argv) > 1 else "build/h3_vae_output.bin"
    out_dir = sys.argv[2] if len(sys.argv) > 2 else "build/video_frames_final"
    mp4_out = sys.argv[3] if len(sys.argv) > 3 else "build/h3_output_final.mp4"
    fps = int(sys.argv[4]) if len(sys.argv) > 4 else 8
    
    os.makedirs(out_dir, exist_ok=True)
    
    with open(vae_output, 'rb') as f:
        dims = struct.unpack('ii', f.read(8))
        data = np.frombuffer(f.read(), dtype=np.float32).reshape(dims)
    print(f"VAE output: {dims}, range [{data.min():.4f}, {data.max():.4f}]")
    
    # Layout: [3136, 3072] where 3072 = R[1024] + G[1024] + B[1024]
    # Each token -> 32x32 patch, planar format
    num_tokens = dims[0]  # 3136
    PH, PW = 32, 32  # patch size
    C = 3
    patch_pixels = PH * PW  # 1024
    
    # 3136 tokens = 7 frames * 448 tokens per frame
    # 448 = 16 * 28 grid
    TH, TW = 16, 28  # token grid per frame
    tokens_per_frame = TH * TW  # 448
    num_frames = num_tokens // tokens_per_frame  # 7
    
    print(f"Frames: {num_frames}, grid: {TH}x{TW}, patch: {PH}x{PW}")
    print(f"Output resolution: {TH*PH}x{TW*PW} = {TH*PH}x{TW*PW}")
    
    frames = np.zeros((num_frames, C, TH*PH, TW*PW), dtype=np.float32)
    
    for t in range(num_frames):
        for i in range(TH):
            for j in range(TW):
                token_idx = t * tokens_per_frame + i * TW + j
                token = data[token_idx]
                # Planar: first 1024 = R, next 1024 = G, last 1024 = B
                r = token[:patch_pixels].reshape(PH, PW)
                g = token[patch_pixels:2*patch_pixels].reshape(PH, PW)
                b = token[2*patch_pixels:].reshape(PH, PW)
                frames[t, 0, i*PH:(i+1)*PH, j*PW:(j+1)*PW] = r
                frames[t, 1, i*PH:(i+1)*PH, j*PW:(j+1)*PW] = g
                frames[t, 2, i*PH:(i+1)*PH, j*PW:(j+1)*PW] = b
    
    # Save frames as PNG
    from PIL import Image
    for t in range(num_frames):
        frame = frames[t].transpose(1, 2, 0)  # [H, W, C]
        # Normalize using global percentile across all frames
        p1, p99 = np.percentile(frame, [1, 99])
        fn = (frame - p1) / (p99 - p1 + 1e-8)
        fn = np.clip(fn, 0, 1)
        img = (fn * 255).astype(np.uint8)
        Image.fromarray(img).save(f"{out_dir}/frame_{t:04d}.png")
        print(f"  Frame {t}: R={img[:,:,0].mean():.1f} G={img[:,:,1].mean():.1f} B={img[:,:,2].mean():.1f}")
    
    # Encode MP4
    cmd = ["ffmpeg", "-y", "-framerate", str(fps), "-i", f"{out_dir}/frame_%04d.png",
           "-c:v", "h264_nvenc", "-pix_fmt", "yuv420p", "-preset", "p6", "-tune", "hq", "-b:v", "10M", mp4_out]
    subprocess.run(cmd, check=True)
    size_mb = os.path.getsize(mp4_out) / 1e6
    print(f"Saved: {mp4_out} ({size_mb:.1f} MB)")

if __name__ == "__main__":
    main()
