#!/usr/bin/env python3
"""VAE output -> unpatchify with overlap blending -> ImageNet denorm -> MP4"""
import numpy as np
import struct
import subprocess
import os

# Read VAE output [3136, 3072]
with open('build/h3_vae_decoded.bin', 'rb') as f:
    rows, cols = struct.unpack('ii', f.read(8))
    data = np.frombuffer(f.read(), dtype=np.float32).reshape(rows, cols)
    print(f'VAE output: shape=[{rows},{cols}], range=[{data.min():.4f}, {data.max():.4f}]')

# Unpatchify with raised cosine overlap blending
C, pt, ph, pw = 3, 4, 16, 16
T, H, W = 7, 16, 28

# Reshape to [T, H, W, C, pt, ph, pw]
patches = data.reshape(T, H, W, C, pt, ph, pw)

# Full output dimensions
out_T = T * pt  # 28
out_H = H * ph  # 256
out_W = W * pw  # 448

# Create raised cosine window for overlap blending
def make_rcos(size, margin):
    """Raised cosine window: 0 at edges, 1 in center, smooth ramp"""
    w = np.ones(size, dtype=np.float32)
    margin = min(margin, size // 2)
    if margin > 0:
        ramp = 0.5 * (1 - np.cos(np.pi * np.arange(margin) / margin))
        w[:margin] = ramp
        w[-margin:] = ramp[::-1]
    return w

# Use 4px overlap (pt=4, so margin=4 means full overlap for temporal)
# For spatial (ph=pw=16), margin=4 gives smooth blending
overlap = 4
wt = make_rcos(pt, min(overlap, pt//2))
wh = make_rcos(ph, min(overlap, ph//2))
ww = make_rcos(pw, min(overlap, pw//2))

# 3D window = outer product of all three
window_3d = wt[:, None, None] * wh[None, :, None] * ww[None, None, :]
print(f'Window: min={window_3d.min():.3f}, max={window_3d.max():.3f}')

# Accumulate with overlap-add
video = np.zeros((C, out_T, out_H, out_W), dtype=np.float64)
weights = np.zeros((out_T, out_H, out_W), dtype=np.float64)

for t in range(T):
    for h in range(H):
        for w in range(W):
            # Apply window to patch
            windowed = patches[t, h, w].astype(np.float64) * window_3d
            # Accumulate
            video[:, t*pt:(t+1)*pt, h*ph:(h+1)*ph, w*pw:(w+1)*pw] += windowed
            weights[t*pt:(t+1)*pt, h*ph:(h+1)*ph, w*pw:(w+1)*pw] += window_3d[0]

# Normalize by accumulated weights
video /= np.maximum(weights[None, ...], 1e-8)
print(f'Blended: shape={video.shape}, range=[{video.min():.4f}, {video.max():.4f}]')

# ImageNet denormalize
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float64)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float64)
for c in range(3):
    video[c] = video[c] * IMAGENET_STD[c] + IMAGENET_MEAN[c]

# Clip and convert to uint8
video = np.clip(video, 0, 1)
video_uint8 = (video * 255).astype(np.uint8)

# Check quilt ratio after blending
img = video_uint8[:, 14]  # frame 14
h_diffs = []
for y in range(16, 256, 16):
    diff = np.abs(img[:, y, :].astype(float) - img[:, y-1, :].astype(float)).mean()
    h_diffs.append(diff)
interior_diffs = []
for y in range(1, 256):
    if y % 16 != 0:
        diff = np.abs(img[:, y, :].astype(float) - img[:, y-1, :].astype(float)).mean()
        interior_diffs.append(diff)
print(f'Quilt ratio after blending: {np.mean(h_diffs)/max(np.mean(interior_diffs), 0.1):.2f}')

# Save as raw video [T, H, W, C]
video_thwc = np.transpose(video_uint8, (1, 2, 3, 0))  # [28, 256, 448, 3]
raw_path = 'build/h3_raw_video_blend.bin'
video_thwc.tofile(raw_path)
print(f'Saved raw: {raw_path}')

# Encode to MP4
mp4_path = 'build/h3_final_blended.mp4'
cmd = [
    'ffmpeg', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
    '-s', '448x256', '-r', '24', '-i', raw_path,
    '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-preset', 'fast', '-crf', '20',
    mp4_path
]
result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
if result.returncode == 0:
    print(f'MP4 saved: {mp4_path} ({os.path.getsize(mp4_path)} bytes)')
else:
    print(f'ffmpeg error: {result.stderr[-300:]}')

# Save blended frames
from PIL import Image
for t in [0, 7, 14, 21, 27]:
    Image.fromarray(video_thwc[t]).save(f'build/h3_frame_blend_{t:02d}.png')
    print(f'Saved frame {t}: build/h3_frame_blend_{t:02d}.png')
