"""Decode H3 latents using Wan2GP's VAE and save as PNG/MP4."""
import struct, sys, os
import numpy as np

sys.path.insert(0, 'D:/code/Wan2GP')
os.chdir('C:/Users/eman5/WuBuMM')

def main():
    latents_file = sys.argv[1] if len(sys.argv) > 1 else 'build/h3_video_latent_v4_fixed.bin'
    out_dir = sys.argv[2] if len(sys.argv) > 2 else 'build/video_frames_wan2gp'
    mp4_out = sys.argv[3] if len(sys.argv) > 3 else 'build/h3_output_wan2gp.mp4'
    
    os.makedirs(out_dir, exist_ok=True)
    
    # Load DiT output
    with open(latents_file, 'rb') as f:
        dims = struct.unpack('iiii', f.read(16))
        latents = np.frombuffer(f.read(), dtype=np.float32).reshape(dims).copy()
    print(f'DiT output: {dims}, range=[{latents.min():.4f}, {latents.max():.4f}]')
    
    import torch
    lat_tensor = torch.from_numpy(latents).unsqueeze(0).float()  # [1, 24, 7, 16, 28]
    print(f'Latent tensor: {lat_tensor.shape}')
    
    # Use Wan2GP's VAE through the handler
    from models.minimax_h3.minimax_h3_main import MiniMaxH3Pipeline
    
    # Actually, let me use a simpler approach - load the VAE from the reference
    from reference.ComfyUI-RH-MiniMax-H3.minimax_h3_nodes.runtime.qwen_encoder.helpers import load_video_vae

    vae = load_video_vae('D:/code/Wan2GP/ckpts/MiniMax-H3-video_vae_fp16.safetensors')
    print(f'VAE loaded: {type(vae)}')

    # Decode
    with torch.no_grad():
        decoded = vae.decode(lat_tensor)

    print(f'Decoded: {decoded.shape}')
