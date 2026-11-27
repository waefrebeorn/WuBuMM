#!/usr/bin/env python3
"""Unpatchify with proper overlap blending to eliminate grid artifacts."""
import numpy as np
import subprocess
import os

def unpatchify_blended(vae_output, blend_margin=8):
    """Convert VAE output [3136, 3072] to video [C, T*pt, H*ph, W*pw] with blending.
    
    Uses raised cosine window blending across patch boundaries.
    blend_margin: number of pixels to blend at each boundary (max 8 for 16px patches)
    """
    T, H, W = 7, 16, 28
    C, pt, ph, pw = 3, 4, 16, 16
    
    # Reshape to [T, H, W, C, pt, ph, pw]
    patches = vae_output.reshape(T, H, W, C, pt, ph, pw)
    
    # Output dimensions
    out_T = T * pt  # 28
    out_H = H * ph  # 256
    out_W = W * pw  # 448
    
    # Create raised cosine blend window for spatial dimensions
    # For a patch of size 16 with blend_margin 8:
    # - First 8 pixels: ramp from 0 to 1
    # - Middle pixels: 1
    # - Last 8 pixels: ramp from 1 to 0
    def make_blend_window(size, margin):
        """Create 1D blend window with raised cosine ramps at boundaries."""
        w = np.ones(size)
        if margin > 0:
            # Ensure margin doesn't exceed half the size
            margin = min(margin, size // 2)
            # Raised cosine ramp: 0.5 * (1 - cos(pi * x / margin))
            ramp = 0.5 * (1 - np.cos(np.pi * np.arange(margin) / margin))
            w[:margin] = ramp
            w[-margin:] = ramp[::-1]
        return w
    
    # Create 4D blend window [pt, ph, pw]
    wt = make_blend_window(pt, min(blend_margin, pt//2))
    wh = make_blend_window(ph, min(blend_margin, ph//2))
    ww = make_blend_window(pw, min(blend_margin, pw//2))
    
    # 4D window as outer product
    window = wt[:, None, None] * wh[None, :, None] * ww[None, None, :]
    
    # Apply window to patches
    windowed = patches * window[None, None, None, :, :, :, :]
    
    # Accumulate into output canvas
    video = np.zeros((C, out_T, out_H, out_W), dtype=np.float32)
    weight = np.zeros((out_T, out_H, out_W), dtype=np.float32)
    
    for t in range(T):
        for h in range(H):
            for w in range(W):
                t_start = t * pt
                h_start = h * ph
                w_start = w * pw
                
                video[:, t_start:t_start+pt, h_start:h_start+ph, w_start:w_start+pw] += \
                    windowed[t, h, w].transpose(1, 2, 3, 0)  # [C, pt, ph, pw] -> need [C, pt, ph, pw]
                weight[t_start:t_start+pt, h_start:h_start+ph, w_start:w_start+pw] += \
                    window[pt-1, :, :]  # Wrong dimension!
    
    # This approach is getting complicated. Let me use a simpler method.
    return None

def unpatchify_simple(vae_output):
    """Simple unpatchify without blending."""
    T, H, W = 7, 16, 28
    C, pt, ph, pw = 3, 4, 16, 16
    patches = vae_output.reshape(T, H, W, C, pt, ph, pw)
    
    # Direct assembly: [T, H, W, C, pt, ph, pw] -> [C, T*pt, H*ph, W*pw]
    video = np.zeros((C, T*pt, H*ph, W*pw), dtype=np.float32)
    
    for t in range(T):
        for h in range(H):
            for w in range(W):
                video[:, t*pt:(t+1)*pt, h*ph:(h+1)*ph, w*pw:(w+1)*pw] = patches[t, h, w]
    
    return video

def unpatchify_overlap(vae_output, overlap=8):
    """Unpatchify with overlap-add blending.
    
    Each patch is windowed with a raised cosine, then accumulated.
    The overlap region is the blend margin.
    """
    T, H, W = 7, 16, 28
    C, pt, ph, pw = 3, 4, 16, 16
    
    patches = vae_output.reshape(T, H, W, C, pt, ph, pw)
    
    out_T = T * pt
    out_H = H * ph
    out_W = W * pw
    
    # Output accumulators
    video = np.zeros((C, out_T, out_H, out_W), dtype=np.float32)
    weights = np.zeros((out_T, out_H, out_W), dtype=np.float32)
    
    # Create window for spatial dims (ph, pw)
    # Use raised cosine with overlap
    def make_raised_cosine(size, overlap):
        w = np.ones(size)
        if overlap > 0:
            overlap = min(overlap, size // 2)
            ramp = 0.5 * (1 - np.cos(np.pi * np.arange(overlap) / overlap))
            w[:overlap] = ramp
            w[-overlap:] = ramp[::-1]
        return w
    
    wh = make_raised_cosine(ph, overlap)
    ww = make_raised_cosine(pw, overlap)
    wt = make_raised_cosine(pt, min(overlap, pt//2))
    
    for t in range(T):
        for h in range(H):
            for w in range(W):
                patch = patches[t, h, w]  # [C, pt, ph, pw]
                
                windowed = patch * (wt[:, None, None] * wh[None, :, None] * ww[None, None, :])
                
                # Accumulate
                t0, h0, w0 = t*pt, h*ph, w*pw
                video[:, t0:t0+pt, h0:h0+ph, w0:w0+pw] += windowed
                weights[t0:t0+pt, h0:h0+ph, w0:w0+pw] += wt[:, None, None] * wh[None, :, None] * ww[None, None, :]
    
    # Normalize by weights
    weights = np.maximum(weights, 1e-8)
    video = video / weights[None, :, :, :]
    
    return video

# Load VAE output
with open('build/h3_vae_from_dit.bin', 'rb') as f:
    dims = np.frombuffer(f.read(8), dtype=np.int32)
    vae_out = np.frombuffer(f.read(), dtype=np.float32).reshape(dims[0], dims[1])

# Try different overlap values
for overlap in [0, 2, 4, 8, 12, 16]:
    if overlap == 0:
        video = unpatchify_simple(vae_out)
    else:
        video = unpatchify_overlap(vae_out, overlap=overlap)
    
    # Denormalize
    IMAGENET_MEAN = np.array([0.485, 0.456, 0.406])
    IMAGENET_STD = np.array([0.229, 0.224, 0.225])
    for c in range(3):
        video[c] = video[c] * IMAGENET_STD[c] + IMAGENET_MEAN[c]
    video = np.clip(video, 0, 1)
    
    # Check seam ratio
    frame = video[:, 0].transpose(1, 2, 0) * 255  # [H, W, C]
    
    # Measure block-level seam
    bs = 16
    h, w = frame.shape[0]//bs, frame.shape[1]//bs
    block_means = np.zeros((h, w, 3))
    for i in range(h):
        for j in range(w):
            block_means[i,j] = frame[i*bs:(i+1)*bs, j*bs:(j+1)*bs].mean(axis=(0,1))
    
    diffs_h = np.abs(block_means[:,1:,:] - block_means[:,:-1,:]).mean()
    diffs_v = np.abs(block_means[1:,:,:] - block_means[:-1,:,:]).mean()
    
    print(f'Overlap {overlap:2d}: block diff H={diffs_h:.1f}, V={diffs_v:.1f}, video range=[{video.min():.3f}, {video.max():.3f}]')

# Generate video with best overlap
best_overlap = 8
video = unpatchify_overlap(vae_out, overlap=best_overlap)
for c in range(3):
    video[c] = video[c] * IMAGENET_STD[c] + IMAGENET_MEAN[c]
video = np.clip(video, 0, 1)
frames = (video * 255).astype(np.uint8).transpose(1, 2, 3, 0)

fn = f'build/h3_blended_{best_overlap}.mp4'
cmd = ['ffmpeg', '-y', '-f', 'rawvideo', '-vcodec', 'rawvideo', '-s', '448x256',
       '-pix_fmt', 'rgb24', '-r', '24', '-i', 'pipe:0', '-c:v', 'libx264',
       '-pix_fmt', 'yuv420p', '-preset', 'fast', '-crf', '18', '-an', fn]
proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
proc.stdin.write(frames.tobytes())
proc.stdin.close()
proc.wait()
print(f'\nSaved: {fn} ({os.path.getsize(fn)} bytes)')
