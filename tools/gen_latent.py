#!/usr/bin/env python3
"""Generate post-flow latent from PyTorch encoder for C decoder test."""
import torch
import torch.nn.functional as F
import numpy as np
import os

MODEL_DIR = r"D:/1aivoice/WuBuMM/models/MiniMax-Music3"
DAV_PATH = os.path.join(MODEL_DIR, "dav.pth")

def main():
    dav = torch.load(DAV_PATH, map_location="cpu", weights_only=True)
    
    sr = 24000
    t = np.linspace(0, 2.0, int(sr * 2.0), dtype=np.float32)
    audio = np.sin(2 * np.pi * 440 * t).astype(np.float32)
    x = torch.from_numpy(audio).unsqueeze(0).unsqueeze(0)
    
    def gated_conv(x, wv, wg, b, k, pad=0):
        v = F.conv1d(x, wv, b, padding=pad)
        g = F.conv1d(x, wg, padding=pad, groups=wv.shape[0])
        out_T = v.shape[2]
        return (v * F.silu(g[:, :, :out_T])).squeeze(0)
    
    def gated_conv_mixed(x, wv, wg, b, k, pad=0):
        v = F.conv1d(x, wv, b, padding=pad)
        g = torch.sigmoid(wg.squeeze())
        return (v * g.unsqueeze(1)).squeeze(0)
    
    # Encoder
    x = gated_conv_mixed(x, dav['encoder.block.0.weight_v'], dav['encoder.block.0.weight_g'],
                         dav['encoder.block.0.bias'], 7)
    enc_ch = [64, 128, 256, 512, 1024]
    enc_stride = [4, 8, 16, 16]
    for blk in range(4):
        for u in range(3):
            a = dav[f'encoder.block.{blk+1}.block.{u}.block.0.alpha'].squeeze().unsqueeze(1)
            x = x + (1/a) * torch.sin(a*x)**2
            x = gated_conv(x.unsqueeze(0), dav[f'encoder.block.{blk+1}.block.{u}.block.1.weight_v'],
                          dav[f'encoder.block.{blk+1}.block.{u}.block.1.weight_g'],
                          dav[f'encoder.block.{blk+1}.block.{u}.block.1.bias'], 7)
            a = dav[f'encoder.block.{blk+1}.block.{u}.block.2.alpha'].squeeze().unsqueeze(1)
            x = x + (1/a) * torch.sin(a*x)**2
            x = gated_conv(x.unsqueeze(0), dav[f'encoder.block.{blk+1}.block.{u}.block.3.weight_v'],
                          dav[f'encoder.block.{blk+1}.block.{u}.block.3.weight_g'],
                          dav[f'encoder.block.{blk+1}.block.{u}.block.3.bias'], 1)
        a = dav[f'encoder.block.{blk+1}.block.3.alpha'].squeeze().unsqueeze(1)
        x = x + (1/a) * torch.sin(a*x)**2
        x = F.conv1d(x.unsqueeze(0), dav[f'encoder.block.{blk+1}.block.4.weight_v'],
                    dav[f'encoder.block.{blk+1}.block.4.bias'], stride=enc_stride[blk]).squeeze(0)
    a = dav['encoder.block.5.alpha'].squeeze().unsqueeze(1)
    x = x + (1/a) * torch.sin(a*x)**2
    x = gated_conv(x.unsqueeze(0), dav['encoder.block.6.weight_v'],
                  dav['encoder.block.6.weight_g'], dav['encoder.block.6.bias'], 3)
    mean = F.conv1d(x.unsqueeze(0), dav['mean_proj.weight'], dav['mean_proj.bias']).squeeze(0)
    logs = F.conv1d(x.unsqueeze(0), dav['logs_proj.weight'], dav['logs_proj.bias']).squeeze(0)
    eps = torch.randn_like(mean)
    z = mean + torch.exp(0.5 * logs) * eps
    print(f'Pre-flow z: shape={z.shape}, range=[{z.min():.4f}, {z.max():.4f}]')
    
    # Flow forward (FFN only, no attention for now)
    for fi in range(4):
        for g_idx in range(2):
            zg = z[g_idx*32:(g_idx+1)*32].clone()
            pre = F.conv1d(zg.unsqueeze(0), dav[f'flow.flows.{fi*2}.pre.weight'],
                          dav[f'flow.flows.{fi*2}.pre.bias'])
            pre = torch.sigmoid(pre.squeeze(0))  # [256, T]
            for li in range(4):
                h = pre
                tmp = F.conv1d(h.unsqueeze(0), dav[f'flow.flows.{fi*2}.enc.ffn_layers.{li}.conv_1.weight'],
                              dav[f'flow.flows.{fi*2}.enc.ffn_layers.{li}.conv_1.bias'], padding=2)
                tmp = torch.sigmoid(tmp.squeeze(0))
                h = F.conv1d(tmp.unsqueeze(0), dav[f'flow.flows.{fi*2}.enc.ffn_layers.{li}.conv_2.weight'],
                            dav[f'flow.flows.{fi*2}.enc.ffn_layers.{li}.conv_2.bias'], padding=2)
                h = h.squeeze(0)  # [256, T]
                # LayerNorm over channels: normalize each time step
                h = F.layer_norm(h.T, [256],
                               dav[f'flow.flows.{fi*2}.enc.norm_layers_1.{li}.gamma'],
                               dav[f'flow.flows.{fi*2}.enc.norm_layers_1.{li}.beta']).T
                h = F.layer_norm(h.T, [256],
                               dav[f'flow.flows.{fi*2}.enc.norm_layers_2.{li}.gamma'],
                               dav[f'flow.flows.{fi*2}.enc.norm_layers_2.{li}.beta']).T
                pre = h
            post = F.conv1d(pre.unsqueeze(0), dav[f'flow.flows.{fi*2}.post.weight'],
                           dav[f'flow.flows.{fi*2}.post.bias']).squeeze(0)
            z[g_idx*32:(g_idx+1)*32] = zg + post
    
    print(f'Post-flow z: shape={z.shape}, range=[{z.min():.4f}, {z.max():.4f}]')
    z_np = z.numpy().astype(np.float32)
    np.save('build/post_flow_latent.npy', z_np)
    print(f'Saved: {z_np.shape}')

if __name__ == "__main__":
    main()
