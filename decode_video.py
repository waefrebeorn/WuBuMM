#!/usr/bin/env python3
"""
decode_video.py — Unpatchify H3 latents and decode via VAE to video frames.
Usage: python decode_video.py <latents_file> <output_video.mp4>
"""
import sys, struct, subprocess, os, numpy as np

def unpatchify(latents_96, T, H, W):
    """
    Unpatchify [rows, 96] latents to [1, 24, T, H, W].
    Patch size: (pt=1, ph=2, pw=2)
    rows = T * (H//2) * (W//2)
    """
    pt, ph, pw = 1, 2, 2
    t = T // pt
    h = H // ph
    w = W // pw
    assert t * h * w == latents_96.shape[0], f"Token count mismatch: {t*h*w} vs {latents_96.shape[0]}"
    
    # Reshape to [batch, t, h, w, channels, pt, ph, pw]
    packed = latents_96.reshape(-1, t, h, w, 24, pt, ph, pw)
    # Einsum: nthwcrpq -> nctrhpwq
    latent = np.einsum('nthwcrpq->nctrhpwq', packed)
    # Reshape to [batch, 24, T, H, W]
    return latent.reshape(-1, 24, T, H, W)

def main():
    latents_file = sys.argv[1] if len(sys.argv) > 1 else "build/h3_vk2_video_latents.bin"
    output_file = sys.argv[2] if len(sys.argv) > 2 else "build/h3_output.mp4"
    
    # Load latents [seq, 96]
    with open(latents_file, 'rb') as f:
        rows, cols = struct.unpack('ii', f.read(8))
        latents = np.frombuffer(f.read(), dtype=np.float32).reshape(rows, cols)
    
    print(f"Loaded latents: shape={latents.shape}, range=[{latents.min():.4f}, {latents.max():.4f}]")
    
    # Find valid video dimensions
    # rows = T * (H//2) * (W//2)
    # For T=1: (H//2) * (W//2) = rows
    # Try to find reasonable H, W that are multiples of 16
    best = None
    for T in [1, 2, 3, 4]:
        remaining = rows // T
        if rows % T != 0:
            continue
        # Find h, w such that h * w = remaining, h and w are multiples of 8
        for h in range(8, 256, 8):
            if remaining % h == 0:
                w = remaining // h
                if w >= 8 and w % 8 == 0:
                    H, W = h * 2, w * 2
                    if best is None or abs(H - W * 9/16) < abs(best[1] - best[2] * 9/16):
                        best = (T, H, W)
    
    if best is None:
        # Fallback: just use T=1, H=16, W=rows*2
        T, H, W = 1, 16, rows * 2
    else:
        T, H, W = best
    
    print(f"Video dimensions: T={T}, H={H}, W={W}")
    
    # Unpatchify
    video_latents = unpatchify(latents, T, H, W)
    print(f"Unpatchified: shape={video_latents.shape}")
    
    # Save as raw float32 for VAE decoder
    vae_input = "build/h3_vae_input.bin"
    with open(vae_input, 'wb') as f:
        # VAE expects [seq, 24] format
        seq = video_latents.shape[0] * T * (H//2) * (W//2)
        # Actually, VAE expects [rows, 24] where rows = T*(H//2)*(W//2)
        vae_latents = video_latents.reshape(-1, 24)
        dims = np.array([vae_latents.shape[0], 24], dtype=np.int32)
        f.write(dims.tobytes())
        f.write(vae_latents.astype(np.float32).tobytes())
    
    print(f"Saved VAE input: {vae_latents.shape}")
    
    # Run VAE decoder
    vae_exe = "build/h3_vae.exe"
    vae_weights = "D:/code/Wan2GP/ckpts"
    vae_output = "build/h3_vae_output.bin"
    
    if not os.path.exists(vae_exe):
        print(f"VAE decoder not found: {vae_exe}")
        print("Skipping VAE decode. Latents saved to", vae_input)
        return
    
    print("Running VAE decoder...")
    result = subprocess.run([vae_exe, vae_weights, vae_input, vae_output],
                          capture_output=True, text=True, timeout=300)
    print(result.stderr)
    if result.returncode != 0:
        print(f"VAE decode failed: {result.returncode}")
        return
    
    # Load VAE output [seq, 3072]
    with open(vae_output, 'rb') as f:
        od = struct.unpack('ii', f.read(8))
        vae_data = np.frombuffer(f.read(), dtype=np.float32).reshape(od[0], od[1])
    
    print(f"VAE output: shape={vae_data.shape}, range=[{vae_data.min():.4f}, {vae_data.max():.4f}]")
    
    # Convert to video frames
    # VAE output is [rows, 3072] where 3072 = 3 * 16 * 64 (RGB * patch_h * patch_w)
    # Actually for H3 VAE: output is [seq, 3072] where 3072 = 3 * 8 * 128
    # Need to reshape to actual frames
    
    # For now, save as numpy array for further processing
    np.save("build/h3_video_frames.npy", vae_data)
    print(f"Saved video frames to build/h3_video_frames.npy")
    
    # Try to create a simple video using imageio or cv2
    try:
        import imageio
        # Reshape to frames
        frames = []
        for i in range(T):
            # Each frame: reshape from [H/2*W/2, 3072] to [H, W, 3]
            # 3072 = 3 * (H/2) * (W/2) * patch... this is complex
            # For now, just save the raw data
            pass
        print("Video frames saved (raw format)")
    except ImportError:
        print("imageio not available, skipping video encoding")

if __name__ == '__main__':
    main()
