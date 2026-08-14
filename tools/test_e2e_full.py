#!/usr/bin/env python3
"""Full pipeline: encoder -> flow forward (with attn) -> flow inverse -> decoder."""
import torch
import torch.nn.functional as F
import numpy as np

dav = torch.load('D:/1aivoice/WuBuMM/models/MiniMax-Music3/dav.pth', map_location='cpu', weights_only=True)

def flow_step_forward(z_in, dav, fi):
    pre = torch.sigmoid(F.conv1d(z_in.unsqueeze(0), 
        dav[f'flow.flows.{fi*2}.pre.weight'], dav[f'flow.flows.{fi*2}.pre.bias']).squeeze(0))
    h = pre
    for li in range(4):
        # Attention
        q = F.conv1d(h.unsqueeze(0), dav[f'flow.flows.{fi*2}.enc.attn_layers.{li}.conv_q.weight'],
                    dav[f'flow.flows.{fi*2}.enc.attn_layers.{li}.conv_q.bias']).squeeze(0)
        k = F.conv1d(h.unsqueeze(0), dav[f'flow.flows.{fi*2}.enc.attn_layers.{li}.conv_k.weight'],
                    dav[f'flow.flows.{fi*2}.enc.attn_layers.{li}.conv_k.bias']).squeeze(0)
        v = F.conv1d(h.unsqueeze(0), dav[f'flow.flows.{fi*2}.enc.attn_layers.{li}.conv_v.weight'],
                    dav[f'flow.flows.{fi*2}.enc.attn_layers.{li}.conv_v.bias']).squeeze(0)
        T = h.shape[1]
        half_d = 128
        ws = 4
        q1, q2 = q[:half_d], q[half_d:]
        k1, k2 = k[:half_d], k[half_d:]
        rel_k = dav[f'flow.flows.{fi*2}.enc.attn_layers.{li}.emb_rel_k'].squeeze(0)
        rel_v = dav[f'flow.flows.{fi*2}.enc.attn_layers.{li}.emb_rel_v'].squeeze(0)
        attn_out = torch.zeros_like(h)
        for t in range(T):
            t_min, t_max = max(0, t-ws), min(T-1, t+ws)
            nj = t_max - t_min + 1
            scores = torch.zeros(nj)
            for j_idx, j in enumerate(range(t_min, t_max + 1)):
                rel_idx = j - t + ws
                scores[j_idx] = (q1[:, t] * k1[:, j]).sum() + (q1[:, t] * rel_k[rel_idx]).sum() + (q2[:, t] * k2[:, j]).sum()
            scores = F.softmax(scores, dim=0)
            for j_idx, j in enumerate(range(t_min, t_max + 1)):
                rel_idx = j - t + ws
                val = v[:, j].clone()
                val[:half_d] += rel_v[rel_idx]
                attn_out[:, t] += scores[j_idx] * val
        h = h + F.conv1d(attn_out.unsqueeze(0),
                        dav[f'flow.flows.{fi*2}.enc.attn_layers.{li}.conv_o.weight'],
                        dav[f'flow.flows.{fi*2}.enc.attn_layers.{li}.conv_o.bias']).squeeze(0)
        # FFN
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

def flow_step_inverse(z_out, dav, fi, n_iter=20):
    z_in = z_out.clone().detach()
    T = z_out.shape[1]
    d = 32 * T
    for it in range(n_iter):
        z_in.requires_grad_(True)
        z_forward = flow_step_forward(z_in, dav, fi)
        g = z_forward - z_out
        err = g.abs().max().item()
        if err < 1e-6:
            break
        J = torch.zeros(d, d)
        for i in range(d):
            if z_in.grad is not None:
                z_in.grad.zero_()
            g.flatten()[i].backward(retain_graph=True)
            J[i] = z_in.grad.flatten().clone()
        g_flat = g.flatten()
        delta = torch.linalg.solve(J, g_flat)
        z_in = (z_in.flatten() - delta).reshape(32, T).detach()
    return z_in

# Full pipeline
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
eps = torch.randn_like(mean)
z = mean + torch.exp(0.5 * logs) * eps
z = z.squeeze(0)
print(f'Pre-flow z: shape={z.shape}, range=[{z.min():.4f}, {z.max():.4f}]')

# Flow forward
z_flow = z.clone()
for fi in range(4):
    for g_idx in range(2):
        z_flow[g_idx*32:(g_idx+1)*32, :] = flow_step_forward(
            z_flow[g_idx*32:(g_idx+1)*32, :], dav, fi)
print(f'Post-flow z: shape={z_flow.shape}, range=[{z_flow.min():.4f}, {z_flow.max():.4f}]')

# Flow inverse
z_pre = z_flow.clone()
for fi in reversed(range(4)):
    for g_idx in range(2):
        z_pre[g_idx*32:(g_idx+1)*32, :] = flow_step_inverse(
            z_pre[g_idx*32:(g_idx+1)*32, :], dav, fi)
inv_err = (z_pre - z).abs().max()
print(f'Flow inverse: recovery err={inv_err:.6f}')

# Decoder
x = z_pre.unsqueeze(0)
x = F.conv1d(x, dav['dec_in_proj.weight'], dav['dec_in_proj.bias'])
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
