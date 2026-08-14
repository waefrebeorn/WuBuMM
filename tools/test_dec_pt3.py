#!/usr/bin/env python3
"""Test full DAV decoder in PyTorch with correct latent from encoder."""
import torch
import torch.nn.functional as F
import numpy as np
import os

MODEL_DIR = r"D:/1aivoice/WuBuMM/models/MiniMax-Music3"
DAV_PATH = os.path.join(MODEL_DIR, "dav.pth")

def main():
    dav = torch.load(DAV_PATH, map_location="cpu", weights_only=True)

    # Generate audio
    sr = 24000
    t = np.linspace(0, 2.0, int(sr * 2.0), dtype=np.float32)
    audio = np.sin(2 * np.pi * 440 * t).astype(np.float32)
    x = torch.from_numpy(audio).unsqueeze(0).unsqueeze(0)  # [1,1,T]

    # Encoder: block.0 (1->64, k=7)
    v = F.conv1d(x, dav['encoder.block.0.weight_v'], dav['encoder.block.0.bias'])
    g = F.conv1d(x, dav['encoder.block.0.weight_g'])
    out_T = v.shape[2]
    x = v * F.silu(g[:, :, :out_T])  # [1,64,T]

    enc_ch = [64, 128, 256, 512, 1024]
    enc_stride = [4, 8, 16, 16]
    for blk in range(4):
        for u in range(3):
            # Snake1
            a = dav[f'encoder.block.{blk+1}.block.{u}.block.0.alpha']
            x = x + (1/a) * torch.sin(a*x)**2
            # Conv7 (depthwise gate)
            v = F.conv1d(x, dav[f'encoder.block.{blk+1}.block.{u}.block.1.weight_v'],
                        dav[f'encoder.block.{blk+1}.block.{u}.block.1.bias'])
            g = F.conv1d(x, dav[f'encoder.block.{blk+1}.block.{u}.block.1.weight_g'],
                        groups=enc_ch[blk])
            out_T = v.shape[2]
            x = v * F.silu(g[:, :, :out_T])
            # Snake2
            a = dav[f'encoder.block.{blk+1}.block.{u}.block.2.alpha']
            x = x + (1/a) * torch.sin(a*x)**2
            # Conv1 (depthwise gate)
            v = F.conv1d(x, dav[f'encoder.block.{blk+1}.block.{u}.block.3.weight_v'],
                        dav[f'encoder.block.{blk+1}.block.{u}.block.3.bias'])
            g = F.conv1d(x, dav[f'encoder.block.{blk+1}.block.{u}.block.3.weight_g'],
                        groups=enc_ch[blk])
            out_T = v.shape[2]
            x = v * F.silu(g[:, :, :out_T])
        # Mid snake + downsample
        a = dav[f'encoder.block.{blk+1}.block.3.alpha']
        x = x + (1/a) * torch.sin(a*x)**2
        x = F.conv1d(x, dav[f'encoder.block.{blk+1}.block.4.weight_v'],
                    dav[f'encoder.block.{blk+1}.block.4.bias'], stride=enc_stride[blk])

    # Final conv
    a = dav['encoder.block.5.alpha']
    x = x + (1/a) * torch.sin(a*x)**2
    v = F.conv1d(x, dav['encoder.block.6.weight_v'], dav['encoder.block.6.bias'])
    g = F.conv1d(x, dav['encoder.block.6.weight_g'], groups=1024)
    out_T = v.shape[2]
    x = v * F.silu(g[:, :, :out_T])

    mean = F.conv1d(x, dav['mean_proj.weight'], dav['mean_proj.bias'])
    logs = F.conv1d(x, dav['logs_proj.weight'], dav['logs_proj.bias'])
    eps = torch.randn_like(mean)
    z = mean + torch.exp(0.5 * logs) * eps
    print(f"Pre-flow z: shape={z.shape}, range=[{z.min():.4f}, {z.max():.4f}]")

    # Flow forward
    for fi in range(4):
        for g_idx in range(2):
            zg = z[:, g_idx*32:(g_idx+1)*32, :].clone()
            pre = torch.sigmoid(F.conv1d(zg, dav[f'flow.flows.{fi*2}.pre.weight'],
                          dav[f'flow.flows.{fi*2}.pre.bias']))
            for li in range(4):
                h = pre
                h = torch.sigmoid(F.conv1d(h, dav[f'flow.flows.{fi*2}.enc.ffn_layers.{li}.conv_1.weight'],
                            dav[f'flow.flows.{fi*2}.enc.ffn_layers.{li}.conv_1.bias'], padding=2))
                h = F.conv1d(h, dav[f'flow.flows.{fi*2}.enc.ffn_layers.{li}.conv_2.weight'],
                            dav[f'flow.flows.{fi*2}.enc.ffn_layers.{li}.conv_2.bias'], padding=2)
                h = F.layer_norm(h.transpose(1,2), [256],
                               dav[f'flow.flows.{fi*2}.enc.norm_layers_1.{li}.gamma'],
                               dav[f'flow.flows.{fi*2}.enc.norm_layers_1.{li}.beta']).transpose(1,2)
                h = F.layer_norm(h.transpose(1,2), [256],
                               dav[f'flow.flows.{fi*2}.enc.norm_layers_2.{li}.gamma'],
                               dav[f'flow.flows.{fi*2}.enc.norm_layers_2.{li}.beta']).transpose(1,2)
                pre = h
            post = F.conv1d(pre, dav[f'flow.flows.{fi*2}.post.weight'],
                           dav[f'flow.flows.{fi*2}.post.bias'])
            z[:, g_idx*32:(g_idx+1)*32, :] = zg + post

    print(f"Post-flow z: shape={z.shape}, range=[{z.min():.4f}, {z.max():.4f}]")

    # Decoder
    x = F.conv1d(z, dav['dec_in_proj.weight'], dav['dec_in_proj.bias'])
    print(f"dec_in_proj: shape={x.shape}, range=[{x.min():.4f}, {x.max():.4f}]")

    # model.0 (per-channel scaling gate)
    v = F.conv1d(x, dav['decoder.model.0.weight_v'], dav['decoder.model.0.bias'], padding=3)
    g = torch.sigmoid(dav['decoder.model.0.weight_g'].squeeze())
    x = v * g.unsqueeze(1)
    print(f"model.0: shape={x.shape}, range=[{x.min():.4f}, {x.max():.4f}]")

    for s in range(4):
        stride = [16, 16, 8, 4][s]
        # Snake
        a = dav[f'decoder.model.{s+1}.block.0.alpha']
        x = x + (1/a) * torch.sin(a*x)**2
        # Gate (per-channel scaling)
        wg = dav[f'decoder.model.{s+1}.block.1.weight_g'].squeeze()
        x = x * torch.sigmoid(wg).unsqueeze(1)
        # Upsample
        x = F.conv_transpose1d(x, dav[f'decoder.model.{s+1}.block.1.weight_v'],
                              dav[f'decoder.model.{s+1}.block.1.bias'], stride=stride)
        print(f"stage {s}: shape={x.shape}, range=[{x.min():.4f}, {x.max():.4f}]")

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
            print(f"  res {r}: shape={x.shape}, range=[{x.min():.4f}, {x.max():.4f}]")

    a = dav['decoder.model.5.alpha']
    x = x + (1/a) * torch.sin(a*x)**2
    v = F.conv1d(x, dav['decoder.model.6.weight_v'], dav['decoder.model.6.bias'], padding=3)
    g = torch.sigmoid(dav['decoder.model.6.weight_g'].squeeze())
    x = v * g.unsqueeze(1)
    print(f"final: shape={x.shape}, range=[{x.min():.6f}, {x.max():.6f}]")
    print(f"mean={x.mean():.6f}, rms={x.std():.6f}")

if __name__ == "__main__":
    main()
