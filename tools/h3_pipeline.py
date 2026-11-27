#!/usr/bin/env python3
"""
End-to-end H3 video pipeline:
  1. PyTorch VAE decode (bit-exact Wan2GP reference)
  2. Unpatchify [3136,3072] -> [3,28,256,448]
  3. Optional boundary blending
  4. ImageNet denormalize
  5. Encode MP4

Usage: python h3_pipeline.py <dit_output> <safetensors> <mp4_output> [--blend] [--fps FPT] [--crf CRF]
"""
import numpy as np
import struct
import subprocess
import os
import sys

def vae_decode_pytorch(input_file, output_file, safetensors_path):
    """Run the PyTorch VAE decoder subprocess."""
    python_exe = "C:/Users/eman5/AppData/Local/hermes/hermes-agent/venv/Scripts/python.exe"
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vae_decode_pytorch.py")
    
    env = os.environ.copy()
    env['PYTHONPATH'] = ''
    env['HOME'] = 'C:\\Users\\eman5'
    env['USERPROFILE'] = 'C:\\Users\\eman5'
    
    cmd = [python_exe, script, input_file, output_file, safetensors_path]
    print(f"Running PyTorch VAE decoder...")
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=600, env=env)
    
    if result.stdout:
        for line in result.stdout.strip().split('\n'):
            print(f"  {line}")
    if result.returncode != 0:
        print(f"VAE decode FAILED (exit {result.returncode})")
        if result.stderr:
            print(f"  stderr: {result.stderr[-500:]}")
        return False
    return True

def unpatchify(vae_output):
    """[3136, 3072] -> [3, 28, 256, 448] via Wan2GP transpose."""
    C, pt, ph, pw = 3, 4, 16, 16
    T, H, W = 7, 16, 28
    out_T, out_H, out_W = T * pt, H * ph, W * pw  # 28, 256, 448
    
    patches = vae_output.reshape(T, H, W, C, pt, ph, pw)
    # Wan2GP permute: [T,H,W,C,pt,ph,pw] -> [C,T*pt,H*ph,W*pw]
    video = np.transpose(patches, (3, 0, 4, 1, 5, 2, 6)).reshape(C, out_T, out_H, out_W)
    return video.astype(np.float64)

def boundary_blend(video, bw=4):
    """Blend patch boundaries to reduce seam artifacts."""
    C, out_T, out_H, out_W = video.shape
    pt, ph, pw = 4, 16, 16
    
    # Horizontal boundaries (every ph=16 rows)
    for h in range(ph, out_H, ph):
        for offset in range(bw):
            alpha = (offset + 0.5) / (2 * bw)
            if h + offset < out_H and h - offset - 1 >= 0:
                top = video[:, :, h - offset - 1, :].copy()
                bot = video[:, :, h + offset, :].copy()
                video[:, :, h - offset - 1, :] = top * (1 - alpha) + bot * alpha
                video[:, :, h + offset, :] = top * alpha + bot * (1 - alpha)
    
    # Vertical boundaries (every pw=16 cols)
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
        if t < out_T:
            prev = video[:, t - 1, :, :].copy()
            nxt = video[:, t, :, :].copy()
            video[:, t - 1, :, :] = prev * 0.5 + nxt * 0.5
            video[:, t, :, :] = prev * 0.5 + nxt * 0.5
    
    return video

def denormalize(video):
    """ImageNet denormalize: x = x * std + mean, clip to [0,1]."""
    IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float64)
    IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float64)
    for c in range(3):
        video[c] = video[c] * IMAGENET_STD[c] + IMAGENET_MEAN[c]
    return np.clip(video, 0, 1)

def encode_mp4(video, output_path, fps=24, crf=18):
    """Encode [C,T,H,W] float video to MP4 via ffmpeg pipe."""
    C, out_T, out_H, out_W = video.shape
    frames = (video * 255).astype(np.uint8)
    frames = np.transpose(frames, (1, 2, 3, 0))  # [T, H, W, C]
    
    cmd = [
        'ffmpeg', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
        '-s', f'{out_W}x{out_H}', '-r', str(fps),
        '-i', 'pipe:0',
        '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
        '-preset', 'fast', '-crf', str(crf),
        output_path
    ]
    
    p = subprocess.run(cmd, input=frames.tobytes(), capture_output=True, timeout=120)
    if p.returncode != 0:
        stderr = p.stderr.decode('utf-8', errors='replace')[-300:] if p.stderr else ''
        print(f"ffmpeg FAILED (exit {p.returncode}): {stderr}")
        return False
    
    size = os.path.getsize(output_path)
    print(f"MP4 saved: {output_path} ({size} bytes, {out_W}x{out_H}, {out_T} frames @{fps}fps)")
    return True

def compute_quilt_ratio(video):
    """Compute seam ratio (boundary gradient / interior gradient)."""
    C, out_T, out_H, out_W = video.shape
    ph, pw = 16, 16
    f = video[:, 14]  # frame 14
    
    boundary_diffs = []
    for y in range(ph, out_H, ph):
        diff = np.mean(np.abs(f[:, y, :] - f[:, y - 1, :]))
        boundary_diffs.append(diff)
    h_boundary = np.mean(boundary_diffs)
    
    interior_diffs = []
    for y in range(1, out_H):
        if y % ph != 0:
            diff = np.mean(np.abs(f[:, y, :] - f[:, y - 1, :]))
            interior_diffs.append(diff)
    h_interior = np.mean(interior_diffs) if interior_diffs else 1.0
    
    ratio = h_boundary / max(h_interior, 0.01)
    return ratio, h_boundary, h_interior

def main():
    import argparse
    parser = argparse.ArgumentParser(description="H3 Video Pipeline: VAE decode -> unpatchify -> MP4")
    parser.add_argument("dit_output", help="Path to DiT output .bin file")
    parser.add_argument("safetensors", help="Path to VAE safetensors")
    parser.add_argument("mp4_output", help="Output MP4 path")
    parser.add_argument("--blend", action="store_true", help="Apply boundary blending")
    parser.add_argument("--no-blend", action="store_true", help="Skip boundary blending")
    parser.add_argument("--fps", type=int, default=24, help="Output FPS (default 24)")
    parser.add_argument("--crf", type=int, default=18, help="x264 CRF (default 18)")
    parser.add_argument("--keep-raw", action="store_true", help="Keep raw VAE output")
    args = parser.parse_args()
    
    work_dir = os.path.dirname(os.path.abspath(args.mp4_output))
    vae_output_path = os.path.join(work_dir, "h3_vae_decoded.bin")
    
    # Step 1: VAE decode via PyTorch
    if not vae_decode_pytorch(args.dit_output, vae_output_path, args.safetensors):
        return 1
    
    # Step 2: Load VAE output
    with open(vae_output_path, 'rb') as f:
        rows, cols = struct.unpack('ii', f.read(8))
        data = np.frombuffer(f.read(), dtype=np.float32).reshape(rows, cols)
    print(f"VAE output: shape={data.shape}, range=[{data.min():.4f}, {data.max():.4f}], std={data.std():.4f}")
    
    # Step 3: Unpatchify
    video = unpatchify(data)
    print(f"Unpatchified: shape={video.shape}, range=[{video.min():.4f}, {video.max():.4f}]")
    
    # Check quilt ratio before blend
    ratio, boundary, interior = compute_quilt_ratio(video)
    print(f"Quilt ratio (before blend): {ratio:.2f} (boundary={boundary:.2f}, interior={interior:.2f})")
    
    # Step 4: Optional blending
    blend = args.blend
    if not args.no_blend and not args.blend:
        # Auto: blend if ratio > 1.5
        blend = ratio > 1.5
    
    if blend:
        video = boundary_blend(video)
        ratio_after, _, _ = compute_quilt_ratio(video)
        print(f"After blend: range=[{video.min():.4f}, {video.max():.4f}], quilt ratio={ratio_after:.2f}")
    
    # Step 5: Denormalize
    video = denormalize(video)
    frames = np.transpose((video * 255).astype(np.uint8), (1, 2, 3, 0))
    print(f"Denormalized: mean={frames.mean():.1f}, std={frames.std():.1f}")
    print(f"  R={frames[:,:,:,0].mean():.1f}, G={frames[:,:,:,1].mean():.1f}, B={frames[:,:,:,2].mean():.1f}")
    
    # Frame-to-frame diffs
    diffs = [np.abs(frames[i+1].astype(float) - frames[i].astype(float)).mean() for i in range(len(frames)-1)]
    print(f"Frame diffs: avg={np.mean(diffs):.1f}, min={np.min(diffs):.1f}, max={np.max(diffs):.1f}")
    
    # Step 6: Encode MP4
    if not encode_mp4(video, args.mp4_output, fps=args.fps, crf=args.crf):
        return 1
    
    # Save a few preview frames
    from PIL import Image
    for t in [0, 7, 14, 21, 27]:
        if t < len(frames):
            Image.fromarray(frames[t]).save(os.path.join(work_dir, f"preview_{t:02d}.png"))
    
    # Cleanup
    if not args.keep_raw and os.path.exists(vae_output_path):
        os.remove(vae_output_path)
    
    print("\nDone!")
    return 0

if __name__ == "__main__":
    sys.exit(main())
