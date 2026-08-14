#!/usr/bin/env python3
"""Test full DAV decoder in PyTorch."""
import torch
import torch.nn.functional as F
import numpy as np
import os

MODEL_DIR = r"D:/1aivoice/WuBuMM/models/MiniMax-Music3"
DAV_PATH = os.path.join(MODEL_DIR, "dav.pth")

def main():
    dav = torch.load(DAV_PATH, map_location="cpu", weights_only=True)
    
    T = 2
    z = torch.randn(64, T) * 0.1
    
    def snake(x, alpha):
        a = alpha.squeeze().unsqueeze(1)  # [C, 1]
        return x + (1/a) * torch.sin(a*x)**2
    
    def gated_conv_same(x, wv, wg, b, k, pad):
        """Gated conv with depthwise gate (same channels)."""
        v = F.conv1d(x.unsqueeze(0), wv, b, padding=pad)
        g = F.conv1d(x.unsqueeze(0), wg, padding=pad, groups=wv.shape[0])
        out_T = v.shape[2]
        return (v * F.silu(g[:, :, :out_T])).squeeze(0)
    
    def gated_conv_mixed(x, wv, wg, b, k, pad):
        """Gated conv with per-channel scaling (different channels)."""
        v = F.conv1d(x.unsqueeze(0), wv, b, padding=pad)
        g = torch.sigmoid(wg.squeeze())
        return (v * g.unsqueeze(1)).squeeze(0)
    
    # dec_in_proj
    x = F.conv1d(z.unsqueeze(0), dav['dec_in_proj.weight'], dav['dec_in_proj.bias']).squeeze(0)
    print(f"dec_in_proj: shape={x.shape}, range=[{x.min():.4f}, {x.max():.4f}]")
    
    # model.0
    x = gated_conv_mixed(x, dav['decoder.model.0.weight_v'], dav['decoder.model.0.weight_g'],
                         dav['decoder.model.0.bias'], 7, 3)
    print(f"model.0: shape={x.shape}, range=[{x.min():.4f}, {x.max():.4f}]")
    
    # 4 upsample stages
    for s in range(4):
        C_in = [1536, 768, 384, 192][s]
        C_out = [768, 384, 192, 96][s]
        stride = [16, 16, 8, 4][s]
        
        # Snake
        x = snake(x, dav[f'decoder.model.{s+1}.block.0.alpha'])
        # Gate (per-channel scaling)
        wg = dav[f'decoder.model.{s+1}.block.1.weight_g'].squeeze()
        x = x * torch.sigmoid(wg).unsqueeze(1)
        # Upsample
        x = F.conv_transpose1d(x.unsqueeze(0), dav[f'decoder.model.{s+1}.block.1.weight_v'],
                              dav[f'decoder.model.{s+1}.block.1.bias'], stride=stride).squeeze(0)
        print(f"stage {s} upsample: shape={x.shape}, range=[{x.min():.4f}, {x.max():.4f}]")
        
        # 3 res units
        for r in range(3):
            res = x.clone()
            x = snake(x, dav[f'decoder.model.{s+1}.block.{r+2}.block.0.alpha'])
            x = gated_conv_same(x, dav[f'decoder.model.{s+1}.block.{r+2}.block.1.weight_v'],
                               dav[f'decoder.model.{s+1}.block.{r+2}.block.1.weight_g'],
                               dav[f'decoder.model.{s+1}.block.{r+2}.block.1.bias'], 7, 3)
            x = snake(x, dav[f'decoder.model.{s+1}.block.{r+2}.block.2.alpha'])
            x = gated_conv_same(x, dav[f'decoder.model.{s+1}.block.{r+2}.block.3.weight_v'],
                               dav[f'decoder.model.{s+1}.block.{r+2}.block.3.weight_g'],
                               dav[f'decoder.model.{s+1}.block.{r+2}.block.3.bias'], 1, 0)
            x = x + res
            print(f"  res {r}: shape={x.shape}, range=[{x.min():.4f}, {x.max():.4f}]")
    
    # Final
    x = snake(x, dav['decoder.model.5.alpha'])
    x = gated_conv_mixed(x, dav['decoder.model.6.weight_v'], dav['decoder.model.6.weight_g'],
                         dav['decoder.model.6.bias'], 7, 3)
    print(f"final: shape={x.shape}, range=[{x.min():.4f}, {x.max():.4f}]")
    print(f"mean={x.mean():.6f}, rms={x.std():.6f}")

if __name__ == "__main__":
    main()
