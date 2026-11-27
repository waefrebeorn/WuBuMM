#!/usr/bin/env python3
"""Unpatchify with full 3D overlap blending (temporal + spatial)."""
import numpy as np
import subprocess
import os

with open('build/h3_vae_from_dit.bin', 'rb') as f:
    dims = np.frombuffer(f.read(8), dtype=np.int32)
    vae_out = np.frombuffer(f.read(), dtype=np.float32).reshape(dims[0], dims[1])

T, H, W = 7, 16, 28
C, pt, ph, pw = 3, 4, 16, 16
patches = vae_out.reshape(T, H, W, C, pt, ph, pw)

out_T = T * pt
out_H = H * ph
out_W = W * pw

# Output accumulators
video = np.zeros((C, out_T, out_H, out_W), dtype=np.float32)
weights = np.zeros((out_T, out_H, out_W), dtype=np.float32)

# Create raised cosine windows for each dimension
def make_raised_cosine(size, overlap):
    w = np.ones(size)
    if overlap > 0:
        overlap = min(overlap, size // 2)
        ramp = 0.5 * (1 - np.cos(np.pi * np.arange(overlap) / overlap))
        w[:overlap] = ramp
        w[-overlap:] = ramp[::-1]
    return w

# Use overlap of 2 for all dimensions (conservative, eliminates grid)
overlap_t = 1  # temporal overlap (pt=4, so 1 is conservative)
overlap_h = 8  # spatial vertical overlap
overlap_w = 8  # spatial horizontal overlap

wt = make_raised_cosine(pt, overlap_t)
wh = make_raised_cosine(ph, overlap_h)
ww = make_raised_cosine(pw, overlap_w)

print(f"Window T (pt={pt}, overlap={overlap_t}): {wt}")
print(f"Window H (ph={ph}, overlap={overlap_h}): {wh[:4]}...{wh[-4:]}")
print(f"Window W (pw={pw}, overlap={overlap_w}): {ww[:4]}...{ww[-4:]}")

for t in range(T):
    for h in range(H):
        for w in range(W):
            patch = patches[t, h, w]  # [C, pt, ph, pw]
            
            # Apply 3D window
            window = wt[:, None, None] * wh[None, :, None] * ww[None, None, :]
            windowed = patch * window
            
            # Accumulate
            t0, h0, w0 = t*pt, h*ph, w*pw
            video[:, t0:t0+pt, h0:h0+ph, w0:w0+pw] += windowed
            weights[t0:t0+pt, h0:h0+ph, w0:w0+pw] += window

# Normalize
weights = np.maximum(weights, 1e-8)
video = video / weights[None, :, :, :]

# Denormalize
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406])
IMAGENET_STD = np.array([0.229, 0.224, 0.225])
for c in range(3):
    video[c] = video[c] * IMAGENET_STD[c] + IMAGENET_MEAN[c]
video = np.clip(video, 0, 1)

# Check temporal consistency
print(f"\nFrame-to-frame diffs (3D blended):")
for i in range(out_T - 1):
    diff = np.abs(video[:, i] - video[:, i + 1]).mean()
    marker = ' <-- temporal boundary' if i % pt == pt - 1 else ''
    print(f"  Frame {i}->{i + 1}: {diff:.4f}{marker}")

# Check spatial grid
frame = video[:, 0].transpose(1, 2, 0) * 255
bs = 16
h, w = frame.shape[0] // bs, frame.shape[1] // bs
even_means = []
odd_means = []
for i in range(h):
    for j in range(w):
        block = frame[i * bs:(i + 1) * bs, j * bs:(j + 1) * bs].mean()
        if (i + j) % 2 == 0:
            even_means.append(block)
        else:
            odd_means.append(block)
print(f"\nSpatial even/odd diff: {abs(np.mean(even_means) - np.mean(odd_means)):.1f}")

# Generate video
frames = (video * 255).astype(np.uint8).transpose(1, 2, 3, 0)
fn = 'build/h3_blended_3d.mp4'
cmd = ['ffmpeg', '-y', '-f', 'rawvideo', '-vcodec', 'rawvideo', '-s', '448x256',
       '-pix_fmt', 'rgb24', '-r', '24', '-i', 'pipe:0', '-c:v', 'libx264',
       '-pix_fmt', 'yuv420p', '-preset', 'fast', '-crf', '18', '-an', fn]
proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
proc.stdin.write(frames.tobytes())
proc.stdin.close()
proc.wait()
print(f"\nSaved: {fn} ({os.path.getsize(fn)} bytes)")
