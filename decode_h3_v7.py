#!/usr/bin/env python3
"""
decode_h3_latents.py — Decode WuBuMM H3 latents to video using Wan2GP's VAE.
Usage: D:/code/Wan2GP/.venv_win/Scripts/python.exe decode_h3_latents.py build/h3_video_latent_v2.bin build/h3_output_v7.mp4
"""
import sys, struct, os, subprocess
import numpy as np

def load_latents(path):
    """Load latents from WuBuMM binary format [header + float data]."""
    with open(path, 'rb') as f:
        # Try 16-byte header (4 ints: T, H, W, C)
        header = f.read(16)
        dims = struct.unpack('iiii', header)
        data = np.frombuffer(f.read(), dtype=np.float32)
        T, H, W, C = dims
        print(f"Header: T={T}, H={H}, W={W}, C={C}")
        latents = data.reshape(T, H, W, C)
        return latents, (T, H, W, C)

def unpatchify(latents, T, H, W):
    """
    Unpatchify [T, H_patches, W_patches, C*pt*ph*pw] -> [C, T, H, W]
    Patch size: pt=1, ph=2, pw=2
    Input: [T, H/2, W/2, 24]  (since C=16*pt*ph*pw=16*1*2*2=64... hmm)
    
    Actually from the pipeline output: shape=[24, 7, 16, 28]
    This is [C=24, T=7, H_patches=16, W_patches=28]
    Where 24 = channels * patch = 16 * 1 * 2 * 2 / ... 
    
    Let me just reshape based on the actual dimensions.
    """
    C, T, H_p, W_p = latents.shape
    # C = 16 channels * pt * ph * pw / (pt * ph * pw) = 16... but we have 24
    # Actually 24 = 16 * 1.5... that's weird.
    # The output is [24, 7, 16, 28]
    # 24 channels, 7 temporal, 16x28 spatial patches
    # For patch size (1,2,2): C should be 16*1*2*2 = 64, not 24
    # For patch size (1,1,1): C = 16, not 24
    
    # Looking at the original code: VIDEO_CH = 16, NUM_PATCHES = 784
    # The final layer output is [NUM_PATCHES, VIDEO_CH] = [784, 16]
    # But the output says shape=[24, 7, 16, 28]
    # 24*7*16*28 = 75264 = NUM_PATCHES * H = 784 * ... wait, 75264/784 = 96
    # So the output is [NUM_PATCHES, 96] reshaped as [24, 7, 16, 28]
    # 24*7*16*28 = 75264 ✓
    
    # The 96 = VIDEO_CH * patch_size = 16 * (1*2*2) / ... no, 16*6=96? 
    # Actually: the final layer projects to VIDEO_CH * pt * ph * pw = 16 * 1 * 2 * 2 = 64... not 96
    # Or: the output is [seq, 96] where 96 = 16 * 6 (6 = 1*2*3?)
    
    # Let me check: 784 rows * 96 cols = 75264 ✓
    # The reshape to [24, 7, 16, 28]: 24*7*16*28 = 75264 ✓
    # So the latent format is [24, 7, 16, 28] = [C, T, H_patches, W_patches]
    # where C=24 is the channel dimension after final projection
    
    # For H3 VAE: input is [seq, 24] where seq = T * (H/2) * (W/2)
    # 7 * 16 * 28 = 2912... but seq should be 784
    # Hmm, 784 = 7 * 16 * 7... no
    
    # Actually the output shape [24, 7, 16, 28] might be the reshaped version
    # where the original is [784, 96] and 96 = 24*4 (4 = 2*2 patch)
    # So: [784, 24*4] -> [784, 24, 2, 2] -> [7*16*7, 24, 2, 2] -> reshape to video
    
    # Let me just return the raw data and let the VAE handle it
    return latents

def main():
    latent_path = sys.argv[1] if len(sys.argv) > 1 else "build/h3_video_latent_v2.bin"
    output_path = sys.argv[2] if len(sys.argv) > 2 else "build/h3_output_v7.mp4"
    
    latents, (T, H, W, C) = load_latents(latent_path)
    print(f"Loaded latents: shape={latents.shape}, range=[{latents.min():.4f}, {latents.max():.4f}]")
    
    # The output [24, 7, 16, 28] represents:
    # C=24 channels, T=7 temporal, H=16 patches, W=28 patches
    # For H3: patch_size = (1, 2, 2), so video is T*1 x H*2 x W*2 = 7 x 32 x 56
    # But 7 frames at 32x56 is very small...
    
    # Actually for the H3 model, the latent is [seq, 96] where 96 = 16*6
    # and seq = T * (H/ph) * (W/pw) = T * (H/2) * (W/2)
    # With seq=784: if T=1, (H/2)*(W/2)=784, so H*W=3136
    # Common: H=56, W=56 -> (28)*(28)=784 ✓
    
    # So the video is T=1, H=56, W=56 (very small!)
    # Or T=4, (H/2)*(W/2)=196 -> H=W=28 -> video 4x56x56
    # Or T=7, (H/2)*(W/2)=112 -> H=16, W=14 -> video 7x32x28
    # Or T=8, (H/2)*(W/2)=98 -> H=14, W=14 -> video 8x28x28
    
    # The shape [24, 7, 16, 28] suggests T=7, H_patches=16, W_patches=28
    # With patch (1,2,2): video = 7 x 32 x 56
    
    # Reshape to [seq, 24] for VAE input
    # [24, 7, 16, 28] -> [7*16*28, 24] = [3136, 24]
    seq = T * H * W  # 7 * 16 * 28 = 3136
    vae_input = latents.transpose(1, 2, 3, 0).reshape(seq, C)
    print(f"VAE input: shape={vae_input.shape}")
    
    # Save for VAE
    vae_input_path = "build/h3_vae_input.bin"
    with open(vae_input_path, 'wb') as f:
        np.array([seq, C], dtype=np.int32).tofile(f)
        vae_input.astype(np.float32).tofile(f)
    print(f"Saved VAE input to {vae_input_path}")
    
    # Try to use Wan2GP's VAE
    try:
        sys.path.insert(0, r"D:\code\Wan2GP")
        import torch
        from diffusers import AutoencoderKL
        
        vae_path = r"D:\code\Wan2GP\ckpts\MiniMax-H3-video_vae_fp16.safetensors"
        if not os.path.exists(vae_path):
            # Try alternative paths
            for p in [
                r"D:\code\Wan2GP\ckpts\minimax_h3\MiniMax-H3-video_vae_fp16.safetensors",
                r"D:\1aivoice\WuBuMM\models\MiniMax-H3\MiniMax-H3-video_vae_fp16.safetensors",
            ]:
                if os.path.exists(p):
                    vae_path = p
                    break
        
        print(f"Loading VAE from {vae_path}...")
        vae = AutoencoderKL.from_single_file(vae_path, torch_dtype=torch.float16).to("cuda")
        
        # Decode
        latents_torch = torch.from_numpy(vae_input).half().unsqueeze(0).to("cuda")
        # VAE expects [1, C, H, W] format
        # [1, seq, 24] -> [1, 24, H_patches, W_patches] -> but we need spatial layout
        
        # Actually for H3 VAE, the input is [seq, 24] where seq = T*(H/2)*(W/2)
        # The VAE internally reshapes to [1, 24, T, H/2, W/2] or similar
        # Let me just try the standard approach
        
        with torch.no_grad():
            decoded = vae.decode(latents_torch).sample
        
        print(f"Decoded: {decoded.shape}")
        
        # Convert to uint8 frames
        frames = (decoded[0].clamp(-1, 1) + 1) / 2 * 255
        frames = frames.byte().cpu()
        
        # Save as video using ffmpeg
        # frames shape: [C, T, H, W] -> need [T, H, W, C]
        frames_np = frames.permute(1, 2, 3, 0).numpy()
        T_out, H_out, W_out, C_out = frames_np.shape
        print(f"Video: {T_out} frames at {H_out}x{W_out}")
        
        # Save frames as PNGs
        os.makedirs("build/video_frames_v7", exist_ok=True)
        try:
            from PIL import Image
            for t in range(T_out):
                frame = frames_np[t]
                if C_out == 1:
                    frame = frame.squeeze(-1)
                    img = Image.fromarray(frame.numpy(), mode='L')
                else:
                    img = Image.fromarray(frame.numpy(), mode='RGB')
                img.save(f"build/video_frames_v7/frame_{t:04d}.png")
            print(f"Saved {T_out} frames to build/video_frames_v7/")
        except ImportError:
            print("PIL not available, saving raw numpy")
            np.save("build/h3_video_frames_v7.npy", frames_np)
        
        # Encode MP4
        cmd = [
            'ffmpeg', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
            '-s', f'{W_out}x{H_out}', '-r', '24', '-i', 'pipe:0',
            '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '18',
            output_path
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        for t in range(T_out):
            proc.stdin.write(frames_np[t].tobytes())
        proc.stdin.close()
        proc.wait()
        print(f"Video saved: {output_path}")
        
    except Exception as e:
        print(f"VAE decode failed: {e}")
        import traceback
        traceback.print_exc()
        print(f"Latents saved to {vae_input_path} for manual decode")

if __name__ == "__main__":
    main()
