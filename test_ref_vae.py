"""Reference VAE decode using Wan2GP's AutoencoderKLMiniMaxH3"""
import struct, sys, os
import numpy as np

os.chdir('C:/Users/eman5/WuBuMM')

# Load DiT output
with open('build/h3_video_latent_v4_fixed.bin', 'rb') as f:
    dims = struct.unpack('iiii', f.read(16))
    latents = np.frombuffer(f.read(), dtype=np.float32).reshape(dims).copy()
print(f'DiT output: {dims}, range=[{latents.min():.4f}, {latents.max():.4f}]')

import torch
# Reshape to [1, 24, 7, 16, 28] for VAE
lat_tensor = torch.from_numpy(latents).unsqueeze(0).float()
print(f'Latent tensor: {lat_tensor.shape}')

# Load VAE using Wan2GP's loader
sys.path.insert(0, 'D:/code/Wan2GP')
from models.minimax_h3.minimax_h3_main import _load_video_vae

vae = _load_video_vae('D:/code/Wan2GP/ckpts/MiniMax-H3-video_vae_fp16.safetensors')
print(f'VAE: {type(vae)}')

# Decode
with torch.no_grad():
    decoded = vae.decode(lat_tensor)

print(f'Decoded: {decoded.shape}, range=[{decoded.min():.4f}, {decoded.max():.4f}]')

# Save as raw frames
decoded = decoded[0].permute(1, 2, 3, 0).numpy()  # [T, H, W, C]
print(f'Decoded frames: {decoded.shape}')

# Save first frame as PNG
from PIL import Image
frame = decoded[0]  # [H, W, 3]
# Normalize to [0, 255]
p1, p99 = np.percentile(frame, [1, 99])
frame_norm = (frame - p1) / (p99 - p1 + 1e-8)
frame_norm = np.clip(frame_norm, 0, 1)
frame_img = (frame_norm * 255).astype(np.uint8)
Image.fromarray(frame_img).save('build/video_frames_ref/frame_0000.png')
print(f'Saved reference frame')

# Also save the raw latent input to the VAE decoder (after post_quant_conv)
# by hooking into the model
