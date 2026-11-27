#!/usr/bin/env python3
"""Decode all clips and concatenate into final video."""
import sys, os, subprocess, struct
import numpy as np
import torch

sys.path.insert(0, r"D:\code\Wan2GP")
sys.path.insert(0, r"C:\Users\eman5\WuBuMM")

def load_latents(path):
    with open(path, 'rb') as f:
        T, H, W, C = struct.unpack('iiii', f.read(16))
        n = T * H * W * C
        data = np.frombuffer(f.read(4 * n), dtype=np.float32).copy()
    latents = data.reshape(T, H, W, C).transpose(0, 3, 1, 2)
    return torch.from_numpy(latents).unsqueeze(0).float(), (T, H, W, C)

def decode_clip(clip_idx):
    latent_path = f"build/h3_latents_clip{clip_idx}.bin"
    latents, (T, H, W, C) = load_latents(latent_path)
    print(f"Clip {clip_idx}: latents {latents.shape}")
    
    from mmgp import offload
    from shared.attention import attention_shared_state
    with attention_shared_state("sdpa"):
        from models.minimax_h3.minimax_h3_main import _load_video_vae
        vae = _load_video_vae(r"D:\code\Wan2GP\ckpts\MiniMax-H3-video_vae_fp16.safetensors", torch.float16, False)
        vae = vae.to("cuda")
        latents_gpu = latents.half().to("cuda")
        with torch.no_grad():
            decoded = vae.decode(latents_gpu)
        if isinstance(decoded, tuple): decoded = decoded[0]
        frames = decoded.cpu().float().numpy()
    
    # Save as video
    f = frames[0].transpose(1, 2, 3, 0)  # [T, H, W, C]
    T, H, W, C = f.shape
    f = ((f - f.min()) / (f.max() - f.min()) * 255).astype(np.uint8)
    out_path = f"build/h3_clip{clip_idx}.mp4"
    cmd = ['ffmpeg', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', '24', '-i', 'pipe:0',
           '-c:v', 'libx264', '-pix_fmt', 'yuv420p', out_path]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for t in range(T):
        proc.stdin.write(f[t, :, :, :3].tobytes())
    proc.stdin.close()
    proc.wait()
    print(f"  Saved: {out_path}")
    return out_path

# Decode all clips
clip_files = []
for i in range(3):
    clip_files.append(decode_clip(i))

# Concatenate clips
print("Concatenating clips...")
with open("build/concat_list.txt", "w") as f:
    for cf in clip_files:
        f.write(f"file '{os.path.abspath(cf)}'\n")

subprocess.run([
    'ffmpeg', '-y', '-f', 'concat', '-safe', '0',
    '-i', 'build/concat_list.txt',
    '-c', 'copy', 'build/h3_final.mp4'
], check=True)

print("Final video: build/h3_final.mp4")
