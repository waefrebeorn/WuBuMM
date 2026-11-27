#!/usr/bin/env python3
"""VAE output -> unpatchify -> ImageNet denorm -> MP4"""
import numpy as np
import struct
import subprocess
import os
import sys

# Read VAE output [3136, 3072]
with open('build/h3_vae_decoded.bin', 'rb') as f:
    rows, cols = struct.unpack('ii', f.read(8))
    data = np.frombuffer(f.read(), dtype=np.float32).reshape(rows, cols)
    print(f'VAE output: shape=[{rows},{cols}], range=[{data.min():.4f}, {data.max():.4f}], mean={data.mean():.4f}')

# Unpatchify: [3136, 3072] -> [3, 28, 256, 448]
# 3072 = 3 * 4 * 16 * 16 (C * pt * ph * pw)
# 3136 = 7 * 16 * 28 (T * H * W)
C, pt, ph, pw = 3, 4, 16, 16
T, H, W = 7, 16, 28

# Reshape to [T, H, W, C, pt, ph, pw]
patches = data.reshape(T, H, W, C, pt, ph, pw)
# Transpose to [C, T*pt, H*ph, W*pw] = [3, 28, 256, 448]
video = np.transpose(patches, (3, 0, 4, 1, 5, 2, 6)).reshape(C, T*pt, H*ph, W*pw)
print(f'Unpatchified: shape={video.shape} = [{C}, {T*pt}, {H*ph}, {W*pw}]')

# ImageNet denormalize: pixels = vae_out * IMAGENET_STD + IMAGENET_MEAN
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

for c in range(3):
    video[c] = video[c] * IMAGENET_STD[c] + IMAGENET_MEAN[c]

# Clip to [0, 1] and convert to uint8
video = np.clip(video, 0, 1)
video_uint8 = (video * 255).astype(np.uint8)
print(f'Denormalized: range=[{video_uint8.min()}, {video_uint8.max()}], mean={video_uint8.mean():.1f}')

# Check if output looks like real video (not static/grid)
# Real video: std per channel > 5, adjacent frames differ
std_per_channel = [video_uint8[c].std() for c in range(3)]
print(f'Std per channel: R={std_per_channel[0]:.1f}, G={std_per_channel[1]:.1f}, B={std_per_channel[2]:.1f}')

# Check frame-to-frame variation
frame_diffs = []
for t in range(T*pt - 1):
    diff = np.abs(video_uint8[:, t+1].astype(float) - video_uint8[:, t].astype(float)).mean()
    frame_diffs.append(diff)
avg_frame_diff = np.mean(frame_diffs)
print(f'Avg frame diff: {avg_frame_diff:.2f} (static ≈ 0, video > 5)')

# Check spatial variation (not flat)
center_patch = video_uint8[:, T*pt//2, 120:140, 220:240]
spatial_std = center_patch.std()
print(f'Center patch std: {spatial_std:.1f} (flat < 5, structured > 10)')

# Save as raw video for ffmpeg
# Format: [C, T, H, W] -> need [T, H, W, C] for rawvideo
video_thwc = np.transpose(video_uint8, (1, 2, 3, 0))  # [28, 256, 448, 3]
output_path = 'build/h3_raw_video.bin'
video_thwc.tofile(output_path)
print(f'Saved raw video: {output_path} ({os.path.getsize(output_path)} bytes)')

# Encode to MP4 using ffmpeg
mp4_path = 'build/h3_final_output.mp4'
ffmpeg_cmd = [
    'ffmpeg', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
    '-s', f'{W*pw}x{H*ph}', '-r', '24', '-i', output_path,
    '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-preset', 'fast', '-crf', '23',
    mp4_path
]
print(f'\nEncoding to MP4: {" ".join(ffmpeg_cmd)}')
result = subprocess.run(ffmpeg_cmd, capture_output=True, text=True, timeout=120)
if result.returncode == 0:
    print(f'\nMP4 saved: {mp4_path} ({os.path.getsize(mp4_path)} bytes)')
else:
    print(f'ffmpeg failed: {result.stderr[-500:]}')
    # Try with mpeg4 codec as fallback
    mp4_path = 'build/h3_final_output_mpeg4.mp4'
    ffmpeg_cmd2 = [
        'ffmpeg', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
        '-s', f'{W*pw}x{H*ph}', '-r', '24', '-i', output_path,
        '-c:v', 'mpeg4', '-q:v', '5',
        mp4_path
    ]
    result2 = subprocess.run(ffmpeg_cmd2, capture_output=True, text=True, timeout=120)
    if result2.returncode == 0:
        print(f'MPEG4 saved: {mp4_path} ({os.path.getsize(mp4_path)} bytes)')
    else:
        print(f'MPEG4 also failed: {result2.stderr[-300:]}')

# Also save a few PNG frames
try:
    from PIL import Image
    for t in [0, T*pt//4, T*pt//2, 3*T*pt//4, T*pt-1]:
        frame = video_thwc[t]
        img = Image.fromarray(frame)
        img.save(f'build/h3_frame_{t:02d}.png')
        print(f'Saved frame {t}: build/h3_frame_{t:02d}.png')
except ImportError:
    print('PIL not available, skipping PNG export')
