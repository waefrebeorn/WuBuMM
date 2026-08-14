#!/usr/bin/env python3
"""Test decoder with pre-flow latent (eps=0, seed=42)."""
import torch
import torch.nn.functional as F
import numpy as np

dav = torch.load('D:/1aivoice/WuBuMM/models/MiniMax-Music3/dav.pth', map_location='cpu', weights_only=True)
torch.manual_seed(42)

sr = 24000
t = np.linspace(0, 2.0, int(sr * 2.0), dtype=np.float32)
audio = np.sin(2 * np.pi * 440 * t).astype(np.float32)
x = torch.from_numpy(audio).unsqueeze(0).unsqueeze(0)

# Encoder
v = F.conv1d(x, dav['encoder.block.0.weight_v'], dav['encoder.block.0.bias'])
g = torch.sigmoid(dav['encoder.block.0.weight_g'].squeeze())
x = v * g.unsqueeze(1)

enc_ch = [64, 128, 256, 512, 1024]
enc_stride = [4, 8, 16, 16]
for blk in range(4):
    for u in range(3):
        a = dav[f'encoder.block.{blk+1}.block.{u}.block.0.alpha']
        x = x + (1/a) * torch.sin(a*x)**2
        v = F.conv1d(x, dav[f'encoder.block.{blk+1}.block.{u}.block.1.weight_v'],
                    dav[f'encoder.block.{blk+1}.block.{u}.block.1.bias'])
        g = F.conv1d(x, dav[f'encoder.block.{blk+1}.block.{u}.block.1.weight_g'], groups=enc_ch[blk])
        out_T = v.shape[2]
        x = v * F.silu(g[:, :, :out_T])
        a = dav[f'encoder.block.{blk+1}.block.{u}.block.2.alpha']
        x = x + (1/a) * torch.sin(a*x)**2
        v = F.conv1d(x, dav[f'encoder.block.{blk+1}.block.{u}.block.3.weight_v'],
                    dav[f'encoder.block.{blk+1}.block.{u}.block.3.bias'])
        g = F.conv1d(x, dav[f'encoder.block.{blk+1}.block.{u}.block.3.weight_g'], groups=enc_ch[blk])
        out_T = v.shape[2]
        x = v * F.silu(g[:, :, :out_T])
    a = dav[f'encoder.block.{blk+1}.block.3.alpha']
    x = x + (1/a) * torch.sin(a*x)**2
    x = F.conv1d(x, dav[f'encoder.block.{blk+1}.block.4.weight_v'],
                dav[f'encoder.block.{blk+1}.block.4.bias'], stride=enc_stride[blk])

a = dav['encoder.block.5.alpha']
x = x + (1/a) * torch.sin(a*x)**2
v = F.conv1d(x, dav['encoder.block.6.weight_v'], dav['encoder.block.6.bias'])
g = F.conv1d(x, dav['encoder.block.6.weight_g'], groups=1024)
out_T = v.shape[2]
x = v * F.silu(g[:, :, :out_T])

mean = F.conv1d(x, dav['mean_proj.weight'], dav['mean_proj.bias'])
logs = F.conv1d(x, dav['logs_proj.weight'], dav['logs_proj.bias'])
z = mean  # eps=0
print(f'Pre-flow z: shape={z.shape}, range=[{z.min():.4f}, {z.max():.4f}]')

# Decoder
x = F.conv1d(z, dav['dec_in_proj.weight'], dav['dec_in_proj.bias'])
print(f'dec_in_proj: shape={x.shape}, range=[{x.min():.4f}, {x.max():.4f}]')

v = F.conv1d(x, dav['decoder.model.0.weight_v'], dav['decoder.model.0.bias'], padding=3)
g = torch.sigmoid(dav['decoder.model.0.weight_g'].squeeze())
x = v * g.unsqueeze(1)
print(f'model.0: shape={x.shape}, range=[{x.min():.4f}, {x.max():.4f}]')

for s in range(4):
    a = dav[f'decoder.model.{s+1}.block.0.alpha']
    x = x + (1/a) * torch.sin(a*x)**2
    wg = dav[f'decoder.model.{s+1}.block.1.weight_g'].squeeze()
    x = x * torch.sigmoid(wg).unsqueeze(1)
    x = F.conv_transpose1d(x, dav[f'decoder.model.{s+1}.block.1.weight_v'],
                          dav[f'decoder.model.{s+1}.block.1.bias'], stride=[16,16,8,4][s])
    print(f'stage {s}: shape={x.shape}, range=[{x.min():.4f}, {x.max():.4f}]')
    for r in range(3):
        res = x.clone()
        a = dav[f'decoder.model.{s+1}.block.{r+2}.block.0.alpha']
        x = x + (1/a) * torch.sin(a*x)**2
        v = F.conv1d(x, dav[f'decoder.model.{s+1}.block.{r+2}.block.1.weight_v'],
                    dav[f'decoder.model.{s+1}.block.{r+2}.block.1.bias'], padding=3)
        g = F.conv1d(x, dav[f'decoder.model.{s+1}.block.{r+2}.block.1.weight_g'],
                    padding=0, groups=v.shape[1])
        out_T = v.shape[2]
        x = v * F.silu(g[:, :, :out_T])
        a = dav[f'decoder.model.{s+1}.block.{r+2}.block.2.alpha']
        x = x + (1/a) * torch.sin(a*x)**2
        v = F.conv1d(x, dav[f'decoder.model.{s+1}.block.{r+2}.block.3.weight_v'],
                    dav[f'decoder.model.{s+1}.block.{r+2}.block.3.bias'], padding=0)
        g = F.conv1d(x, dav[f'decoder.model.{s+1}.block.{r+2}.block.3.weight_g'],
                    padding=0, groups=v.shape[1])
        out_T = v.shape[2]
        x = v * F.silu(g[:, :, :out_T])
        x = x + res
        print(f'  res {r}: shape={x.shape}, range=[{x.min():.4f}, {x.max():.4f}]')

a = dav['decoder.model.5.alpha']
x = x + (1/a) * torch.sin(a*x)**2
v = F.conv1d(x, dav['decoder.model.6.weight_v'], dav['decoder.model.6.bias'], padding=3)
g = torch.sigmoid(dav['decoder.model.6.weight_g'].squeeze())
x = v * g.unsqueeze(1)
print(f'final: shape={x.shape}, range=[{x.min():.6f}, {x.max():.6f}]')
print(f'mean={x.mean():.6f}, rms={x.std():.6f}')
