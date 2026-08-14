#!/usr/bin/env python3
"""Verify DAV encoder against PyTorch reference."""
import numpy as np
import torch
import torch.nn.functional as F
import ctypes
import os
import struct

MODEL_DIR = r"D:/1aivoice/WuBuMM/models/MiniMax-Music3"
DAV_PATH = os.path.join(MODEL_DIR, "dav.pth")
WEIGHT_DIR = os.path.join(os.path.dirname(__file__), "..", "build", "dav_weights")

def load_dav():
    return torch.load(DAV_PATH, map_location="cpu", weights_only=True)

def wubumm_snake(x, alpha):
    """Snake activation: x + (1/alpha) * sin(alpha*x)^2"""
    return x + (1.0 / alpha) * torch.sin(alpha * x) ** 2

def torch_gated_conv(x, w_v, w_g, b, k, pad=0):
    """Gated convolution: v * silu(g)"""
    v = F.conv1d(x, w_v, b, padding=pad)
    g = F.conv1d(x, w_g, padding=pad)
    out_T = v.shape[2]
    return (v * torch.silu(g[:, :, :out_T])).squeeze(0)

def torch_encoder(dav, audio_np, sr=24000):
    """PyTorch encoder (matching C implementation, no flow)."""
    x = torch.from_numpy(audio_np).unsqueeze(0).unsqueeze(0)  # [1, 1, T]
    
    # model.0: gated conv(1->64, k=7)
    x = torch_gated_conv(x, dav['encoder_block_0_weight_v'], dav['encoder_block_0_weight_g'],
                         dav['encoder_block_0_bias'], 7)
    
    # Blocks 1-4
    enc_ch = [64, 128, 256, 512, 1024]
    enc_stride = [4, 8, 16, 16]
    for blk in range(4):
        C, C_out, stride = enc_ch[blk], enc_ch[blk+1], enc_stride[blk]
        for u in range(3):
            # Snake1
            x = wubumm_snake(x, dav[f'encoder_block_{blk+1}_block_{u}_block_0_alpha'].squeeze())
            # Conv7
            x = torch_gated_conv(x.unsqueeze(0), dav[f'encoder_block_{blk+1}_block_{u}_block_1_weight_v'],
                                dav[f'encoder_block_{blk+1}_block_{u}_block_1_weight_g'],
                                dav[f'encoder_block_{blk+1}_block_{u}_block_1_bias'], 7)
            # Snake2
            x = wubumm_snake(x, dav[f'encoder_block_{blk+1}_block_{u}_block_2_alpha'].squeeze())
            # Conv1
            x = torch_gated_conv(x.unsqueeze(0), dav[f'encoder_block_{blk+1}_block_{u}_block_3_weight_v'],
                                dav[f'encoder_block_{blk+1}_block_{u}_block_3_weight_g'],
                                dav[f'encoder_block_{blk+1}_block_{u}_block_3_bias'], 1)
        # Mid snake
        x = wubumm_snake(x, dav[f'encoder_block_{blk+1}_block_3_alpha'].squeeze())
        # Downsample
        x = F.conv1d(x.unsqueeze(0), dav[f'encoder_block_{blk+1}_block_4_weight_v'],
                    dav[f'encoder_block_{blk+1}_block_4_bias'], stride=stride).squeeze(0)
    
    # Snake + final conv
    x = wubumm_snake(x, dav['encoder_block_5_alpha'].squeeze())
    x = torch_gated_conv(x.unsqueeze(0), dav['encoder_block_6_weight_v'],
                         dav['encoder_block_6_weight_g'], dav['encoder_block_6_bias'], 3)
    
    # VAE projection
    mean = F.conv1d(x.unsqueeze(0), dav['mean_proj_weight'], dav['mean_proj_bias']).squeeze(0)
    logs = F.conv1d(x.unsqueeze(0), dav['logs_proj_weight'], dav['logs_proj_bias']).squeeze(0)
    
    return mean, logs

def c_encoder(audio_np, num_samples):
    """Call C encoder via ctypes."""
    # Build shared lib
    os.system('cd .. && export PATH="/c/msys64/mingw64/bin:/c/msys64/usr/bin:$PATH" && '
              'gcc -O2 -shared -fPIC -I src tools/test_dav_enc.c src/wubumm_dav.c '
              'src/wubumm_snake.c src/wubumm_folded.c -lm -o build/libdav.dll 2>/dev/null')
    
    lib = ctypes.CDLL("../build/libdav.dll")
    
    # Setup function signatures
    lib.wubumm_dav_create.restype = ctypes.c_void_p
    lib.wubumm_dav_create.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.wubumm_dav_encode.restype = ctypes.c_int
    lib.wubumm_dav_encode.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float),
                                       ctypes.POINTER(ctypes.c_float), ctypes.c_int]
    
    dav = lib.wubumm_dav_create(WEIGHT_DIR.encode(), num_samples)
    if not dav:
        print("Failed to create DAV")
        return None
    
    audio_c = audio_np.astype(np.float32).ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    latent = np.zeros(64 * 10, dtype=np.float32)
    latent_c = latent.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    
    frames = lib.wubumm_dav_encode(dav, audio_c, latent_c, num_samples)
    return latent[:64*frames].reshape(64, frames), frames

def main():
    dav = load_dav()
    sr = 24000
    dur = 2.0
    t = np.linspace(0, dur, int(sr * dur), dtype=np.float32)
    audio = np.sin(2 * np.pi * 440 * t).astype(np.float32)
    
    # PyTorch encoder
    mean_torch, logs_torch = torch_encoder(dav, audio)
    print(f"PyTorch encoder: mean shape={mean_torch.shape}, range=[{mean_torch.min():.4f}, {mean_torch.max():.4f}]")
    print(f"PyTorch encoder: logs shape={logs_torch.shape}, range=[{logs_torch.min():.4f}, {logs_torch.max():.4f}]")
    
    # C encoder
    latent_c, frames = c_encoder(audio, len(audio))
    print(f"C encoder: frames={frames}, shape={latent_c.shape}")
    print(f"C encoder: latent range=[{latent_c.min():.4f}, {latent_c.max():.4f}]")

if __name__ == "__main__":
    main()
