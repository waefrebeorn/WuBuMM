#!/usr/bin/env python3
"""VAE output -> unpatchify with vectorized boundary blending -> MP4"""
import numpy as np
import struct
import subprocess
import os

with open('build/h3_vae_decoded.bin', 'rb') as f:
    rows, cols = struct.unpack('ii', f.read(8))
    data = np.frombuffer(f.read(), dtype=np.float32).reshape(rows, cols)

C, pt, ph, pw = 3, 4, 16, 16
T, H, W = 7, 16, 28
out_T, out_H, out_W = T*pt, H*ph, W*pw

patches = data.reshape(T, H, W, C, pt, ph, pw)
video = np.transpose(patches, (3, 0, 4, 1, 5, 2, 6)).reshape(C, out_T, out_H, out_W).astype(np.float64)
print(f'Unpatchified: range=[{video.min():.2f}, {video.max():.2f}]')

# Vectorized boundary blending
bw = 4  # blend width (4px on each side = 8px total blend zone)

# Horizontal boundaries (every ph=16 pixels)
for h in range(ph, out_H, ph):
    for offset in range(bw):
        alpha = (offset + 0.5) / (2 * bw)
        if h + offset < out_H and h - offset - 1 >= 0:
            top = video[:, :, h - offset - 1, :].copy()
            bot = video[:, :, h + offset, :].copy()
            video[:, :, h - offset - 1, :] = top * (1 - alpha) + bot * alpha
            video[:, :, h + offset, :] = top * alpha + bot * (1 - alpha)

# Vertical boundaries (every pw=16 pixels)
for w in range(pw, out_W, pw):
    for offset in range(bw):
        alpha = (offset + 0.5) / (2 * bw)
        if w + offset < out_W and w - offset - 1 >= 0:
            left = video[:, :, :, w - offset - 1].copy()
            right = video[:, :, :, w + offset].copy()
            video[:, :, :, w - offset - 1] = left * (1 - alpha) + right * alpha
            video[:, :, :, w + offset] = left * alpha + right * (1 - alpha)

# Temporal boundaries (every pt=4 frames)
for t in range(pt, out_T, pt):
    alpha = 0.5
    if t + 1 <= out_T and t - 1 >= 0:
        prev = video[:, t-1, :, :].copy()
        nxt = video[:, t, :, :].copy() if t < out_T else prev
        if t < out_T:
            video[:, t-1, :, :] = prev * 0.5 + nxt * 0.5
            video[:, t, :, :] = prev * 0.5 + nxt * 0.5

print(f'After blend: range=[{video.min():.2f}, {video.max():.2f}]')

# Quilt check
f = video[:, 14]
# Boundary rows: 15/16, 31/32, 47/48, ..., 239/240 (15 boundaries)
boundary_diffs = []
for y in range(ph, out_H, ph):
    diff = np.mean(np.abs(f[:, y, :] - f[:, y-1, :]))
    boundary_diffs.append(diff)
h_diffs = np.mean(boundary_diffs)
# Interior: non-boundary rows
interior_diffs = []
for y in range(1, out_H):
    if y % ph != 0:
        diff = np.mean(np.abs(f[:, y, :] - f[:, y-1, :]))
        interior_diffs.append(diff)
interior = np.mean(interior_diffs) if interior_diffs else 1.0
print(f'Quilt ratio: {h_diffs/max(interior,0.1):.2f} (boundary={h_diffs:.2f}, interior={interior:.2f})')

# Denormalize
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406])
IMAGENET_STD = np.array([0.229, 0.224, 0.225])
for c in range(3):
    video[c] *= IMAGENET_STD[c]
    video[c] += IMAGENET_MEAN[c]
video = np.clip(video, 0, 1)
vu = (video * 255).astype(np.uint8)

# Frame diffs
frames = np.transpose(vu, (1, 2, 3, 0))  # [T,H,W,C]
diffs = [np.abs(frames[i+1].astype(float) - frames[i].astype(float)).mean() for i in range(out_T-1)]
print(f'Frame diffs: avg={np.mean(diffs):.1f}, min={np.min(diffs):.1f}, max={np.max(diffs):.1f}')
print(f'Channel stds: R={vu[0].std():.1f}, G={vu[1].std():.1f}, B={vu[2].std():.1f}')

# Save
frames.tofile('build/h3_raw_blend2.bin')
mp4 = 'build/h3_final_blend2.mp4'
r = subprocess.run(['ffmpeg','-y','-f','rawvideo','-pix_fmt','rgb24','-s','448x256','-r','24',
    '-i','build/h3_raw_blend2.bin','-c:v','libx264','-pix_fmt','yuv420p','-preset','fast','-crf','18',mp4],
    capture_output=True, text=True, timeout=120)
print(f'MP4: {mp4} ({os.path.getsize(mp4)} bytes)' if r.returncode==0 else f'Error: {r.stderr[-200:]}')

from PIL import Image
for t in [0,7,14,21,27]:
    Image.fromarray(frames[t]).save(f'build/h3_blend2_{t:02d}.png')
