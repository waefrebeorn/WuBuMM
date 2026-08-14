#!/usr/bin/env python3
"""
Train RVQ tokenizer on Flow-VAE latents from Cleveland Brown album.
Uses the PyTorch reference to extract latents, then trains k-means codebooks.
"""
import torch
import torch.nn.functional as F
import numpy as np
import os
import sys

MODEL_DIR = r"D:/1aivoice/WuBuMM/models/MiniMax-Music3"
DAV_PATH = os.path.join(MODEL_DIR, "dav.pth")
ALBUM_DIR = r"D:\Archive\OldAI\OldAIDrive\RVC3"  # Cleveland Brown album

def load_dav():
    return torch.load(DAV_PATH, map_location="cpu", weights_only=True)

def snake(x, alpha):
    a = alpha.squeeze().unsqueeze(1) if alpha.dim() > 1 else alpha
    return x + (1.0 / (a + 1e-9)) * torch.sin(a * x) ** 2

def gated_conv(x, wv, wg, b, k, pad=0):
    v = F.conv1d(x, wv, b, padding=pad)
    g = F.conv1d(x, wg, padding=pad, groups=wv.shape[0])
    out_T = v.shape[2]
    return (v * F.silu(g[:, :, :out_T])).squeeze(0)

def gated_conv_mixed(x, wv, wg, b, k, pad=0):
    v = F.conv1d(x.unsqueeze(0), wv, b, padding=pad)
    g = torch.sigmoid(wg.squeeze())
    return (v * g.unsqueeze(1)).squeeze(0)

def flow_step_forward(z_in, dav, fi):
    pre = torch.sigmoid(F.conv1d(z_in.unsqueeze(0), 
        dav[f'flow.flows.{fi*2}.pre.weight'], dav[f'flow.flows.{fi*2}.pre.bias']).squeeze(0))
    h = pre
    for li in range(4):
        tmp = torch.sigmoid(F.conv1d(h.unsqueeze(0),
            dav[f'flow.flows.{fi*2}.enc.ffn_layers.{li}.conv_1.weight'],
            dav[f'flow.flows.{fi*2}.enc.ffn_layers.{li}.conv_1.bias'], padding=2).squeeze(0))
        h = F.conv1d(tmp.unsqueeze(0),
            dav[f'flow.flows.{fi*2}.enc.ffn_layers.{li}.conv_2.weight'],
            dav[f'flow.flows.{fi*2}.enc.ffn_layers.{li}.conv_2.bias'], padding=2).squeeze(0)
        h = F.layer_norm(h.T, [256],
            dav[f'flow.flows.{fi*2}.enc.norm_layers_1.{li}.gamma'],
            dav[f'flow.flows.{fi*2}.enc.norm_layers_1.{li}.beta']).T
        h = F.layer_norm(h.T, [256],
            dav[f'flow.flows.{fi*2}.enc.norm_layers_2.{li}.gamma'],
            dav[f'flow.flows.{fi*2}.enc.norm_layers_2.{li}.beta']).T
    post = F.conv1d(h.unsqueeze(0), dav[f'flow.flows.{fi*2}.post.weight'],
        dav[f'flow.flows.{fi*2}.post.bias']).squeeze(0)
    return z_in + post

def encode_audio(dav, audio_tensor):
    """Encode audio through Flow-VAE to get latent."""
    x = audio_tensor.unsqueeze(0).unsqueeze(0)  # [1, 1, T]
    
    # Encoder block.0 (1->64, k=7)
    v = F.conv1d(x, dav['encoder.block.0.weight_v'], dav['encoder.block.0.bias'])
    g = F.conv1d(x, dav['encoder.block.0.weight_g'])
    x = v * F.silu(g)
    
    # Encoder blocks 1-5
    enc_ch = [64, 128, 256, 512, 1024]
    enc_stride = [2, 4, 4, 5, 5]
    # ... (simplified - need full encoder)
    
    # For now, just return the mean_proj output
    # Full encoder is complex - let's use a simpler approach
    return x

def find_audio_files(directory):
    """Find all audio files in directory."""
    audio_exts = {'.wav', '.mp3', '.flac', '.ogg', '.m4a'}
    files = []
    for root, dirs, filenames in os.walk(directory):
        for fn in filenames:
            ext = os.path.splitext(fn)[1].lower()
            if ext in audio_exts:
                files.append(os.path.join(root, fn))
    return files

def main():
    dav = load_dav()
    
    # Find Cleveland Brown album audio files
    audio_files = find_audio_files(ALBUM_DIR)
    print(f"Found {len(audio_files)} audio files")
    
    if not audio_files:
        print("No audio files found! Using synthetic test data.")
        # Generate synthetic latent data for testing
        np.random.seed(42)
        num_frames = 1000
        latents = np.random.randn(64, num_frames).astype(np.float32) * 0.5
    else:
        # TODO: Load audio, encode through Flow-VAE, collect latents
        print("Audio loading not yet implemented")
        return
    
    # Train RVQ using k-means (Python prototype)
    print(f"Training RVQ on {num_frames} frames...")
    
    # Layer 0: 16384 codes
    from sklearn.cluster import MiniBatchKMeans
    
    latents_T = latents.T  # [T, 64]
    
    # Layer 0
    print("Training layer 0 (16384 codes)...")
    kmeans0 = MiniBatchKMeans(n_clusters=16384, batch_size=4096, max_iter=100, random_state=42)
    kmeans0.fit(latents_T)
    codes0 = kmeans0.labels_
    codebook0 = kmeans0.cluster_centers_.astype(np.float32)
    residual0 = latents_T - kmeans0.cluster_centers_[codes0]
    
    print(f"  Layer 0 done. Residual norm: {np.linalg.norm(residual0, axis=1).mean():.6f}")
    
    # Layers 1-7
    codebooks = [codebook0]
    codes_all = [codes0]
    residual = residual0
    
    for l in range(1, 8):
        print(f"Training layer {l} (1024 codes)...")
        kmeans = MiniBatchKMeans(n_clusters=1024, batch_size=4096, max_iter=50, random_state=42)
        kmeans.fit(residual)
        codes = kmeans.labels_
        cb = kmeans.cluster_centers_.astype(np.float32)
        residual = residual - cb[codes]
        codebooks.append(cb)
        codes_all.append(codes)
        print(f"  Layer {l} done. Residual norm: {np.linalg.norm(residual, axis=1).mean():.6f}")
    
    # Save codebooks
    out_dir = "build/rvq_codebooks"
    os.makedirs(out_dir, exist_ok=True)
    for l, cb in enumerate(codebooks):
        cb.tofile(f"{out_dir}/codebook_{l}.bin")
        print(f"Saved codebook_{l}: {cb.shape}")
    
    # Compute final reconstruction error
    recon = np.zeros_like(latents_T)
    for l in range(8):
        recon += codebooks[l][codes_all[l]]
    rmse = np.sqrt(np.mean((latents_T - recon) ** 2))
    print(f"\nFinal reconstruction RMSE: {rmse:.6f}")

if __name__ == "__main__":
    main()
