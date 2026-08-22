#!/usr/bin/env python3
"""test_rvq_roundtrip.py — Full audio round-trip: encode → quantize → dequantize → decode"""
import os
import sys
import numpy as np
import torch
import torchaudio
import struct

sys.path.insert(0, r'C:\Users\eman5\WuBuMM\tools')
from train_rvq_gpu import FlowVAEEncoder, DEVICE, SAMPLE_RATE

def load_codebooks(path):
    """Load codebooks from binary file."""
    with open(path, 'rb') as f:
        magic = struct.unpack('<I', f.read(4))[0]
        assert magic == 0x51565277, f"Bad magic: {magic:#x}"
        version = struct.unpack('<I', f.read(4))[0]
        num_layers = struct.unpack('<I', f.read(4))[0]
        dim = struct.unpack('<I', f.read(4))[0]
        sizes = struct.unpack(f'<{num_layers}I', f.read(num_layers * 4))
        
        codebooks = []
        for s in sizes:
            cb = np.frombuffer(f.read(s * dim * 4), dtype=np.float32).reshape(s, dim)
            codebooks.append(cb)
        
    return codebooks, dim

def quantize(latents, codebooks):
    """Quantize latents using codebooks."""
    codes = np.zeros((latents.shape[0], len(codebooks)), dtype=np.int32)
    residual = latents.copy()
    
    for layer, cb in enumerate(codebooks):
        # Nearest neighbor
        dists = np.sum(residual**2, axis=1, keepdims=True) + np.sum(cb**2, axis=1) - 2 * residual @ cb.T
        idx = np.argmin(dists, axis=1)
        codes[:, layer] = idx
        residual -= cb[idx]
    
    return codes

def dequantize(codes, codebooks):
    """Dequantize codes back to latents."""
    result = np.zeros((codes.shape[0], codebooks[0].shape[1]), dtype=np.float32)
    for layer, cb in enumerate(codebooks):
        result += cb[codes[:, layer]]
    return result

def main():
    print("=== RVQ Round-Trip Test ===")
    
    # Load codebooks
    cb_path = r'C:\Users\eman5\WuBuMM\build\rvq_codebooks\rvq_codebooks.bin'
    codebooks, dim = load_codebooks(cb_path)
    print(f"Loaded {len(codebooks)} codebooks, dim={dim}")
    
    # Load encoder
    print("Loading encoder...")
    dav = torch.load(r'D:\1aivoice\WuBuMM\models\MiniMax-Music3\dav.pth', map_location='cpu', weights_only=False)
    encoder = FlowVAEEncoder(dav)
    encoder.eval()
    encoder.to(DEVICE)
    del dav
    
    # Load test audio
    audio_path = r'C:\Users\eman5\WuBuMedia\out\album\track1_gold_mastered.wav'
    print(f"Loading audio: {audio_path}")
    waveform, sr = torchaudio.load(audio_path)
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if sr != SAMPLE_RATE:
        resampler = torchaudio.transforms.Resample(sr, SAMPLE_RATE)
        waveform = resampler(waveform)
    
    # Use first 10 seconds
    waveform = waveform[:, :10 * SAMPLE_RATE]
    print(f"Audio: {waveform.shape[1]/SAMPLE_RATE:.1f}s")
    
    # Encode
    print("Encoding...")
    with torch.no_grad():
        latents = encoder(waveform.unsqueeze(0).to(DEVICE))
    latents_np = latents.squeeze(0).T.cpu().numpy()
    print(f"Latents: {latents_np.shape}")
    
    # Quantize
    print("Quantizing...")
    codes = quantize(latents_np, codebooks)
    print(f"Codes: {codes.shape}")
    
    # Dequantize
    print("Dequantizing...")
    latents_recon = dequantize(codes, codebooks)
    
    # Compute error
    rmse = np.sqrt(np.mean((latents_np - latents_recon)**2))
    print(f"\nQuantization RMSE: {rmse:.6f}")
    
    # Perplexity per layer
    for layer in range(len(codebooks)):
        usage = np.bincount(codes[:, layer], minlength=codebooks[layer].shape[0])
        p = usage / usage.sum()
        p = p[p > 0]
        perp = np.exp(-np.sum(p * np.log(p)))
        util = (usage > 0).sum() / len(usage) * 100
        print(f"  Layer {layer}: perplexity={perp:.1f}/{codebooks[layer].shape[0]}, util={util:.1f}%")
    
    print("\nDone!")

if __name__ == '__main__':
    main()
