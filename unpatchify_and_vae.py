#!/usr/bin/env python3
"""
unpatchify_and_vae.py — Unpatchify H3 latents [72,96] → [1,24,T,H,W] → VAE decode → video frames
"""
import struct, numpy as np, subprocess, os, sys

def unpatchify(latents_96, T, H, W):
    """Unpatchify [rows, 96] → [1, 24, T, H, W]"""
    pt, ph, pw = 1, 2, 2
    t = T // pt
    h = H // ph
    w = W // pw
    assert t * h * w == latents_96.shape[0], f"Token count mismatch: {t*h*w} vs {latents_96.shape[0]}"
    packed = latents_96.reshape(-1, t, h, w, 24, pt, ph, pw)
    latent = np.einsum('nthwcrpq->nctrhpwq', packed)
    return latent.reshape(-1, 24, T, H, W)

def main():
    latents_file = "build/h3_vk2_video_latents.bin"
    
    # Load latents
    with open(latents_file, 'rb') as f:
        rows, cols = struct.unpack('ii', f.read(8))
        latents = np.frombuffer(f.read(), dtype=np.float32).reshape(rows, cols)
    print(f"Loaded latents: {latents.shape}, range=[{latents.min():.4f}, {latents.max():.4f}]")
    
    # Determine video dimensions
    # rows = T * (H//2) * (W//2)
    # For T=1: (H//2) * (W//2) = 72
    T = 1
    h_half = 6
    w_half = 12
    H = h_half * 2  # 12
    W = w_half * 2  # 24
    print(f"Video dimensions: T={T}, H={H}, W={W} (tokens={T*h_half*w_half})")
    
    # Unpatchify
    video_latents = unpatchify(latents, T, H, W)
    print(f"Unpatchified: shape={video_latents.shape}")
    
    # Save as VAE input [rows, 24]
    vae_latents = video_latents.reshape(-1, 24)
    vae_input_file = "build/h3_vae_input.bin"
    with open(vae_input_file, 'wb') as f:
        dims = np.array([vae_latents.shape[0], 24], dtype=np.int32)
        f.write(dims.tobytes())
        f.write(vae_latents.astype(np.float32).tobytes())
    print(f"Saved VAE input: {vae_latents.shape}")
    
    # Run VAE decoder
    vae_exe = "build/h3_vae.exe"
    vae_weights = "D:/code/Wan2GP/ckpts"
    vae_output_file = "build/h3_vae_output.bin"
    
    if not os.path.exists(vae_exe):
        print(f"VAE decoder not found: {vae_exe}")
        return
    
    print("Running VAE decoder...")
    result = subprocess.run(
        [vae_exe, vae_weights, vae_input_file, vae_output_file],
        capture_output=True, text=True, timeout=300,
        cwd="C:/Users/eman5/WuBuMM"
    )
    print(result.stderr[-2000:] if result.stderr else "")
    if result.returncode != 0:
        print(f"VAE decode failed: {result.returncode}")
        return
    
    # Load VAE output
    with open(vae_output_file, 'rb') as f:
        od = struct.unpack('ii', f.read(8))
        vae_data = np.frombuffer(f.read(), dtype=np.float32).reshape(od[0], od[1])
    print(f"VAE output: shape={vae_data.shape}, range=[{vae_data.min():.4f}, {vae_data.max():.4f}]")
    
    # VAE output is [rows, 3072] where 3072 = 3 * 32 * 32 (for 32x32 patches)
    # Actually for H3 VAE: 3072 = 3 * (H/2) * (W/2) * patch_h * patch_w
    # For our case: 3072 = 3 * 32 * 32 = 3072
    # Each token produces a 32x32 RGB patch
    # We need to arrange these patches into the full frame
    
    # For H=12, W=24: we have 6*12=72 patches, each 32x32
    # Full frame: 6*32=192 high, 12*32=384 wide
    patch_h, patch_w = 32, 32
    n_patches = vae_data.shape[0] // 3
    # Actually vae_data is [rows*3, 1024] or [rows, 3072]
    # 3072 = 3 * 1024 = 3 * 32 * 32
    # So each row of 3072 = one RGB patch of 32x32
    
    # Reshape to [rows, 3, 32, 32]
    patches = vae_data.reshape(-1, 32, 32, 3)  # [rows, H, W, C]
    print(f"Patches: {patches.shape}")
    
    # Arrange into frame
    # h_half=6 patches vertically, w_half=12 patches horizontally
    frame = np.zeros((h_half * 32, w_half * 32, 3), dtype=np.float32)
    for i in range(h_half):
        for j in range(w_half):
            idx = i * w_half + j
            if idx < len(patches):
                frame[i*32:(i+1)*32, j*32:(j+1)*32, :] = patches[idx]
    
    # Normalize to 0-255
    frame = np.clip((frame - frame.min()) / (frame.max() - frame.min() + 1e-8) * 255, 0, 255).astype(np.uint8)
    
    # Save as image
    try:
        from PIL import Image
        img = Image.fromarray(frame)
        img.save("build/h3_output_frame.png")
        print(f"Saved frame to build/h3_output_frame.png ({frame.shape[1]}x{frame.shape[0]})")
    except ImportError:
        # Save as raw numpy
        np.save("build/h3_output_frame.npy", frame)
        print("PIL not available, saved as numpy array")
    
    # Also save as simple video (just one frame repeated)
    try:
        import imageio
        frames = [frame] * 24  # 24 frames = 1 second at 24fps
        imageio.mimsave("build/h3_output.mp4", frames, fps=24)
        print("Saved video to build/h3_output.mp4")
    except ImportError:
        print("imageio not available, skipping video encoding")

if __name__ == '__main__':
    main()
