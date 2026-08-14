#!/usr/bin/env python3
"""Test DAV decoder vs PyTorch reference."""
import numpy as np
import torch
import torch.nn.functional as F
import ctypes
import os

MODEL_DIR = r"D:/1aivoice/WuBuMM/models/MiniMax-Music3"
DAV_PATH = os.path.join(MODEL_DIR, "dav.pth")

def load_dav():
    return torch.load(DAV_PATH, map_location="cpu", weights_only=True)

def dav_encoder_fwd(dav, audio_np):
    """PyTorch encoder forward pass."""
    x = torch.from_numpy(audio_np).unsqueeze(0)  # [1, T]
    # model.0: gated conv(1->64, k=7)
    v = F.conv1d(x, dav['encoder_block_0_weight_v'], dav['encoder_block_0_bias'], padding=0)
    g = F.conv1d(x, dav['encoder_block_0_weight_g'])
    x = v * torch.silu(g)
    x = x.squeeze(0)  # [C, T]
    
    # Blocks 1-4
    enc_ch = [64, 128, 256, 512, 1024]
    enc_stride = [4, 8, 16, 16]
    for blk in range(4):
        C, C_out, stride = enc_ch[blk], enc_ch[blk+1], enc_stride[blk]
        for u in range(3):
            # Snake
            a = dav[f'encoder_block_{blk+1}_block_{u}_block_0_alpha'].squeeze()
            x = x + (1/a) * (a * x)**2  # simplified snake
            # Conv7
            v = F.conv1d(x.unsqueeze(0), dav[f'encoder_block_{blk+1}_block_{u}_block_1_weight_v'],
                        dav[f'encoder_block_{blk+1}_block_{u}_block_1_bias'], padding=0)
            g = F.conv1d(x.unsqueeze(0), dav[f'encoder_block_{blk+1}_block_{u}_block_1_weight_g'])
            x = (v * torch.silu(g)).squeeze(0)
            # Snake2
            a = dav[f'encoder_block_{blk+1}_block_{u}_block_2_alpha'].squeeze()
            x = x + (1/a) * (a * x)**2
            # Conv1
            v = F.conv1d(x.unsqueeze(0), dav[f'encoder_block_{blk+1}_block_{u}_block_3_weight_v'],
                        dav[f'encoder_block_{blk+1}_block_{u}_block_3_bias'], padding=0)
            g = F.conv1d(x.unsqueeze(0), dav[f'encoder_block_{blk+1}_block_{u}_block_3_weight_g'])
            x = (v * torch.silu(g)).squeeze(0)
        # Mid snake + downsample
        a = dav[f'encoder_block_{blk+1}_block_3_alpha'].squeeze()
        x = x + (1/a) * (a * x)**2
        x = F.conv1d(x.unsqueeze(0), dav[f'encoder_block_{blk+1}_block_4_weight_v'],
                    dav[f'encoder_block_{blk+1}_block_4_bias'], stride=stride).squeeze(0)
    
    # Snake + final conv
    a = dav['encoder_block_5_alpha'].squeeze()
    x = x + (1/a) * (a * x)**2
    v = F.conv1d(x.unsqueeze(0), dav['encoder_block_6_weight_v'], dav['encoder_block_6_bias'], padding=0)
    g = F.conv1d(x.unsqueeze(0), dav['encoder_block_6_weight_g'])
    x = (v * torch.silu(g)).squeeze(0)
    
    # VAE projection
    mean = F.conv1d(x.unsqueeze(0), dav['mean_proj_weight'], dav['mean_proj_bias']).squeeze(0)
    logs = F.conv1d(x.unsqueeze(0), dav['logs_proj_weight'], dav['logs_proj_bias']).squeeze(0)
    
    # Sample
    eps = torch.randn_like(mean)
    z = mean + torch.exp(0.5 * logs) * eps
    
    # Flow
    for fi in range(4):
        z_flow = z.clone()
        for step in range(4):
            pre = F.conv1d(z_flow.unsqueeze(0), dav[f'flow_flows_{fi*2}_pre_weight'],
                          dav[f'flow_flows_{fi*2}_pre_bias']).squeeze(0)
            pre = pre / (1 + torch.exp(-pre))  # sigmoid
            for li in range(4):
                h = F.conv1d(pre.unsqueeze(0), dav[f'flow_flows_{fi*2}_enc_ffn_layers_{li}_conv_1_weight'],
                            dav[f'flow_flows_{fi*2}_enc_ffn_layers_{li}_conv_1_bias'], padding=2).squeeze(0)
                h = h / (1 + torch.exp(-h))
                h = F.conv1d(h.unsqueeze(0), dav[f'flow_flows_{fi*2}_enc_ffn_layers_{li}_conv_2_weight'],
                            dav[f'flow_flows_{fi*2}_enc_ffn_layers_{li}_conv_2_bias'], padding=2).squeeze(0)
                # LayerNorm
                h = F.layer_norm(h, [256], dav[f'flow_flows_{fi*2}_enc_norm_layers_1_{li}_gamma'],
                                dav[f'flow_flows_{fi*2}_enc_norm_layers_1_{li}_beta'])
                pre = h
            post = F.conv1d(pre.unsqueeze(0), dav[f'flow_flows_{fi*2}_post_weight'],
                           dav[f'flow_flows_{fi*2}_post_bias']).squeeze(0)
            z_flow = z_flow + post
        z = z_flow
    
    return z

def main():
    dav = load_dav()
    sr = 24000
    t = np.linspace(0, 2.0, int(sr * 2.0), dtype=np.float32)
    audio = np.sin(2 * np.pi * 440 * t).astype(np.float32)
    
    z = dav_encoder_fwd(dav, audio)
    print(f"PyTorch encoder: z shape = {z.shape}, range = [{z.min():.3f}, {z.max():.3f}]")
    
    # Now test C encoder
    lib = ctypes.CDLL("./build/test_dav_rt.exe")  # need shared lib
    
if __name__ == "__main__":
    main()
