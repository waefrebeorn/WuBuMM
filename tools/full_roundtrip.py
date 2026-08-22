#!/usr/bin/env python3
"""
full_roundtrip.py — Complete audio round-trip proof:
  audio → Flow-VAE encode → RVQ quantize → RVQ dequantize → Flow-VAE decode → audio

Proves the RVQ tokenizer works end-to-end on real audio.
"""
import os
import sys
import struct
import time
import numpy as np
import torch
import torchaudio

sys.path.insert(0, r'C:\Users\eman5\WuBuMM\tools')
from train_rvq_gpu import FlowVAEEncoder, DEVICE, SAMPLE_RATE, load_codebooks

# We need the decoder too
class Snake(torch.nn.Module):
    def __init__(self, alpha_data):
        super().__init__()
        self.alpha = torch.nn.Parameter(alpha_data.clone())
    def forward(self, x):
        return x + (1.0 / self.alpha) * torch.sin(self.alpha * x) ** 2

class WNConvTranspose1d(torch.nn.Module):
    def __init__(self, in_ch, out_ch, kernel, stride=1):
        super().__init__()
        self.stride = stride
        self.kernel = kernel
        self.v = torch.nn.Parameter(torch.randn(in_ch, out_ch, kernel) * 0.1)
        self.g = torch.nn.Parameter(torch.ones(out_ch, 1, 1))
        self.b = torch.nn.Parameter(torch.zeros(out_ch))
    def forward(self, x):
        v_norm = self.v / (self.v.norm(dim=(0,2), keepdim=True) + 1e-8)
        w = self.g * v_norm
        if self.stride > 1:
            x = torch.nn.functional.conv_transpose1d(x, w, bias=self.b, stride=self.stride)
        else:
            x = torch.nn.functional.conv_transpose1d(x, w, bias=self.b)
        return x

class WNConv1d(torch.nn.Module):
    def __init__(self, in_ch, out_ch, kernel, stride=1):
        super().__init__()
        self.stride = stride
        self.kernel = kernel
        self.v = torch.nn.Parameter(torch.randn(out_ch, in_ch, kernel) * 0.1)
        self.g = torch.nn.Parameter(torch.ones(out_ch, 1, 1))
        self.b = torch.nn.Parameter(torch.zeros(out_ch))
    def forward(self, x):
        v_norm = self.v / (self.v.norm(dim=(1,2), keepdim=True) + 1e-8)
        w = self.g * v_norm
        pad = self.kernel // 2
        x = torch.nn.functional.pad(x, (pad, pad))
        return torch.nn.functional.conv1d(x, w, bias=self.b, stride=self.stride)

class ResBlock(torch.nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.snake1 = Snake(torch.ones(1, ch, 1))
        self.conv1 = torch.nn.Conv1d(ch, ch, 7, padding=3)
        self.snake2 = Snake(torch.ones(1, ch, 1))
        self.conv2 = torch.nn.Conv1d(ch, ch, 1)
    def forward(self, x):
        h = self.snake1(x)
        h = self.conv1(h)
        h = self.snake2(h)
        h = self.conv2(h)
        return x + h

class FlowVAEDecoder(torch.nn.Module):
    def __init__(self, dav):
        super().__init__()
        # model.0: WNConv(1024→1536, 7)
        self.model0 = WNConv1d(1024, 1536, 7)
        self.model0.v.data = dav['decoder.model.0.weight_v']
        self.model0.g.data = dav['decoder.model.0.weight_g']
        self.model0.b.data = dav['decoder.model.0.bias']
        
        # model.1: Snake(1536) → ConvT(1536→768, s16) → 3xResBlock(768)
        self.model1_snake = Snake(dav['decoder.model.1.block.0.alpha'])
        self.model1_conv = WNConvTranspose1d(1536, 768, 16, stride=16)
        self.model1_res = torch.nn.ModuleList([ResBlock(768) for _ in range(3)])
        
        # model.2: Snake(768) → ConvT(768→384, s16) → 3xResBlock(384)
        self.model2_snake = Snake(dav['decoder.model.2.block.0.alpha'])
        self.model2_conv = WNConvTranspose1d(768, 384, 16, stride=16)
        self.model2_res = torch.nn.ModuleList([ResBlock(384) for _ in range(3)])
        
        # model.3: Snake(384) → ConvT(384→192, s8) → 3xResBlock(192)
        self.model3_snake = Snake(dav['decoder.model.3.block.0.alpha'])
        self.model3_conv = WNConvTranspose1d(384, 192, 8, stride=8)
        self.model3_res = torch.nn.ModuleList([ResBlock(192) for _ in range(3)])
        
        # model.4: Snake(192) → ConvT(192→96, s4) → 3xResBlock(96)
        self.model4_snake = Snake(dav['decoder.model.4.block.0.alpha'])
        self.model4_conv = WNConvTranspose1d(192, 96, 4, stride=4)
        self.model4_res = torch.nn.ModuleList([ResBlock(96) for _ in range(3)])
        
        # model.5: Snake(96)
        self.model5_snake = Snake(dav['decoder.model.5.alpha'])
        
        # model.6: WNConv(96→1, 7)
        self.model6 = WNConv1d(96, 1, 7)
        self.model6.v.data = dav['decoder.model.6.weight_v']
        self.model6.g.data = dav['decoder.model.6.weight_g']
        self.model6.b.data = dav['decoder.model.6.bias']
        
        # dec_in_proj: Conv1d(64→1024, 1)
        self.dec_in_proj = torch.nn.Conv1d(64, 1024, 1)
        self.dec_in_proj.weight.data = dav['dec_in_proj.weight']
        self.dec_in_proj.bias.data = dav['dec_in_proj.bias']
        
        self._load_weights(dav)
    
    def _load_weights(self, dav):
        configs = [
            (1, self.model1_conv, self.model1_res),
            (2, self.model2_conv, self.model2_res),
            (3, self.model3_conv, self.model3_res),
            (4, self.model4_conv, self.model4_res),
        ]
        for num, conv, res_modules in configs:
            prefix = f'decoder.model.{num}'
            conv.v.data = dav[f'{prefix}.block.1.weight_v']
            conv.g.data = dav[f'{prefix}.block.1.weight_g']
            conv.b.data = dav[f'{prefix}.block.1.bias']
            for i in range(3):
                rp = f'{prefix}.block.{2+i}'
                res_modules[i].snake1.alpha.data = dav[f'{rp}.block.0.alpha']
                g = dav[f'{rp}.block.1.weight_g']
                v = dav[f'{rp}.block.1.weight_v']
                v_norm = v / (v.norm(dim=(1,2), keepdim=True) + 1e-8)
                res_modules[i].conv1.weight.data = g.squeeze(-1).unsqueeze(-1) * v_norm
                res_modules[i].conv1.bias.data = dav[f'{rp}.block.1.bias']
                res_modules[i].snake2.alpha.data = dav[f'{rp}.block.2.alpha']
                g = dav[f'{rp}.block.3.weight_g']
                v = dav[f'{rp}.block.3.weight_v']
                v_norm = v / (v.norm(dim=(1,2), keepdim=True) + 1e-8)
                res_modules[i].conv2.weight.data = g.squeeze(-1).unsqueeze(-1) * v_norm
                res_modules[i].conv2.bias.data = dav[f'{rp}.block.3.bias']
    
    def forward(self, latent):
        # latent: [B, 64, T]
        h = self.dec_in_proj(latent)  # → 1024ch
        h = self.model0(h)
        h = self.model1_snake(h)
        h = self.model1_conv(h)
        for res in self.model1_res:
            h = res(h)
        h = self.model2_snake(h)
        h = self.model2_conv(h)
        for res in self.model2_res:
            h = res(h)
        h = self.model3_snake(h)
        h = self.model3_conv(h)
        for res in self.model3_res:
            h = res(h)
        h = self.model4_snake(h)
        h = self.model4_conv(h)
        for res in self.model4_res:
            h = res(h)
        h = self.model5_snake(h)
        audio = self.model6(h)
        return audio  # [B, 1, T']


def quantize(latents, codebooks):
    """Quantize latents [T, 64] → codes [T, 8]"""
    codes = np.zeros((latents.shape[0], len(codebooks)), dtype=np.int32)
    residual = latents.copy()
    for layer, cb in enumerate(codebooks):
        dists = np.sum(residual**2, axis=1, keepdims=True) + np.sum(cb**2, axis=1) - 2 * residual @ cb.T
        idx = np.argmin(dists, axis=1)
        codes[:, layer] = idx
        residual -= cb[idx]
    return codes

def dequantize(codes, codebooks):
    """Dequantize codes [T, 8] → latents [T, 64]"""
    result = np.zeros((codes.shape[0], codebooks[0].shape[1]), dtype=np.float32)
    for layer, cb in enumerate(codebooks):
        result += cb[codes[:, layer]]
    return result

def main():
    print("=" * 60)
    print("FULL ROUND-TRIP PROOF")
    print("audio → encode → quantize → dequantize → decode → audio")
    print("=" * 60)
    
    # Load codebooks
    cb_path = r'C:\Users\eman5\WuBuMM\build\rvq_codebooks\rvq_codebooks.bin'
    codebooks, dim = load_codebooks(cb_path)
    print(f"Loaded {len(codebooks)} codebooks")
    
    # Load model
    print("Loading Flow-VAE...")
    dav = torch.load(r'D:\1aivoice\WuBuMM\models\MiniMax-Music3\dav.pth', map_location='cpu', weights_only=False)
    encoder = FlowVAEEncoder(dav)
    decoder = FlowVAEDecoder(dav)
    encoder.eval()
    decoder.eval()
    encoder.to(DEVICE)
    decoder.to(DEVICE)
    del dav
    print("Model loaded.")
    
    # Load audio
    audio_path = r'C:\Users\eman5\WuBuMedia\out\album\track1_gold_mastered.wav'
    print(f"\nLoading: {audio_path}")
    waveform, sr = torchaudio.load(audio_path)
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if sr != SAMPLE_RATE:
        waveform = torchaudio.transforms.Resample(sr, SAMPLE_RATE)(waveform)
    
    # Use 10 seconds
    waveform = waveform[:, :10 * SAMPLE_RATE]
    print(f"Input audio: {waveform.shape[1]/SAMPLE_RATE:.1f}s, {waveform.shape[1]} samples")
    
    # === STEP 1: ENCODE ===
    print("\n[1] Encoding audio → latents...")
    t0 = time.time()
    with torch.no_grad():
        latents = encoder(waveform.unsqueeze(0).to(DEVICE))
    latents_np = latents.squeeze(0).T.cpu().numpy()  # [T, 64]
    t1 = time.time()
    print(f"  Latents: {latents_np.shape} ({t1-t0:.3f}s)")
    
    # === STEP 2: QUANTIZE ===
    print("\n[2] Quantizing latents → codes...")
    codes = quantize(latents_np, codebooks)
    t2 = time.time()
    print(f"  Codes: {codes.shape} ({t2-t1:.3f}s)")
    
    # === STEP 3: DEQUANTIZE ===
    print("\n[3] Dequantizing codes → reconstructed latents...")
    latents_recon = dequantize(codes, codebooks)
    t3 = time.time()
    print(f"  Reconstructed latents: {latents_recon.shape} ({t3-t2:.3f}s)")
    
    # === STEP 4: DECODE ===
    print("\n[4] Decoding reconstructed latents → audio...")
    latents_recon_tensor = torch.from_numpy(latents_recon.T).unsqueeze(0).float().to(DEVICE)
    with torch.no_grad():
        audio_recon = decoder(latents_recon_tensor)
    audio_recon_np = audio_recon.squeeze().cpu().numpy()
    t4 = time.time()
    print(f"  Output audio: {audio_recon_np.shape} samples ({t4-t3:.3f}s)")
    
    # === ANALYSIS ===
    print("\n" + "=" * 60)
    print("ANALYSIS")
    print("=" * 60)
    
    # Quantization error
    rmse = np.sqrt(np.mean((latents_np - latents_recon)**2))
    print(f"Quantization RMSE: {rmse:.6f}")
    
    # Audio comparison
    audio_orig = waveform.squeeze().numpy()
    min_len = min(len(audio_orig), len(audio_recon_np))
    audio_orig = audio_orig[:min_len]
    audio_recon_np = audio_recon_np[:min_len]
    
    audio_rmse = np.sqrt(np.mean((audio_orig - audio_recon_np)**2))
    audio_corr = np.corrcoef(audio_orig, audio_recon_np)[0, 1]
    print(f"Audio RMSE: {audio_rmse:.6f}")
    print(f"Audio correlation: {audio_corr:.6f}")
    
    # SNR
    signal_power = np.mean(audio_orig**2)
    noise_power = np.mean((audio_orig - audio_recon_np)**2)
    snr = 10 * np.log10(signal_power / noise_power) if noise_power > 0 else float('inf')
    print(f"SNR: {snr:.2f} dB")
    
    # Save output
    out_path = r'C:\Users\eman5\WuBuMM\build\rvq_roundtrip_output.wav'
    audio_recon_clipped = np.clip(audio_recon_np, -1.0, 1.0)
    torchaudio.save(out_path, torch.from_numpy(audio_recon_clipped).unsqueeze(0), SAMPLE_RATE)
    print(f"\nSaved output: {out_path}")
    
    # Also save original for comparison
    orig_path = r'C:\Users\eman5\WuBuMM\build\rvq_roundtrip_original.wav'
    torchaudio.save(orig_path, torch.from_numpy(audio_orig).unsqueeze(0), SAMPLE_RATE)
    print(f"Saved original: {orig_path}")
    
    print("\n" + "=" * 60)
    print("ROUND-TRIP COMPLETE")
    print("=" * 60)

if __name__ == '__main__':
    main()
