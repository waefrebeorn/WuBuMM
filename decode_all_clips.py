#!/usr/bin/env python3
"""Batch decode all clips and concatenate into final video."""
import sys, os, struct, subprocess
import numpy as np
import torch

sys.path.insert(0, r"D:\code\Wan2GP")

def load_latents(path):
    with open(path, 'rb') as f:
        T, H, W, C = struct.unpack('iiii', f.read(16))
        n = T * H * W * C
        data = np.frombuffer(f.read(4 * n), dtype=np.float32).copy()
    latents = data.reshape(T, H, W, C).transpose(0, 3, 1, 2)
    return torch.from_numpy(latents).unsqueeze(0).float(), (T, H, W, C)

def main():
    from mmgp import offload
    from shared.attention import attention_shared_state
    from models.minimax_h3.minimax_h3_main import _load_video_vae

    with attention_shared_state("sdpa"):
        vae_path = r"D:\code\Wan2GP\ckpts\MiniMax-H3-video_vae_fp16.safetensors"
        print("Loading VAE...")
        vae = _load_video_vae(vae_path, torch.float16, False)
        vae = vae.to("cuda")
        print("VAE loaded")

        all_frames = []
        for clip_idx in range(10):
            latent_path = f"build/h3_latents_clip{clip_idx}.bin"
            latents, (T, H, W, C) = load_latents(latent_path)
            print(f"Clip {clip_idx}: decoding {latents.shape}...")

            latents_gpu = latents.half().to("cuda")
            with torch.no_grad():
                decoded = vae.decode(latents_gpu)
            if isinstance(decoded, tuple):
                decoded = decoded[0]

            frames = decoded.cpu().float().numpy()[0]  # [C, T, H, W]
            all_frames.append(frames)
            print(f"  -> {frames.shape[1]} frames")

        # Concatenate along time axis
        full = np.concatenate(all_frames, axis=1)  # [C, T_total, H, W]
        print(f"Full video: {full.shape}")

        # Save as MP4
        f = full.transpose(1, 2, 3, 0)  # [T, H, W, C]
        T, H, W, C = f.shape
        f = ((f - f.min()) / (f.max() - f.min()) * 255).astype(np.uint8)

        cmd = [
            'ffmpeg', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
            '-s', f'{W}x{H}', '-r', '24', '-i', 'pipe:0',
            '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-preset', 'fast',
            'build/h3_final_30s.mp4'
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        for t in range(T):
            proc.stdin.write(f[t, :, :, :3].tobytes())
        proc.stdin.close()
        proc.wait()
        print(f"Video saved: build/h3_final_30s.mp4 ({T} frames, {T/24:.1f}s)")

if __name__ == "__main__":
    main()
