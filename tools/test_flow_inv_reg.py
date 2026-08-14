#!/usr/bin/env python3
"""Test flow inverse with regularized Newton's method."""
import torch
import torch.nn.functional as F
import numpy as np

dav = torch.load('D:/1aivoice/WuBuMM/models/MiniMax-Music3/dav.pth', map_location='cpu', weights_only=True)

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

def flow_step_inverse(z_out, dav, fi, n_iter=30, reg=1e-4):
    """Newton with Tikhonov regularization and line search."""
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
        
        # Compute Jacobian
        J = torch.zeros(d, d)
        for i in range(d):
            if z_in.grad is not None:
                z_in.grad.zero_()
            g.flatten()[i].backward(retain_graph=True)
            J[i] = z_in.grad.flatten().clone()
        
        # Regularized Newton: (J + lambda*I) * delta = g
        g_flat = g.flatten()
        J_reg = J + reg * torch.eye(d)
        delta = torch.linalg.solve(J_reg, g_flat)
        
        # Line search
        alpha = 1.0
        for _ in range(20):
            z_new = (z_in.flatten() - alpha * delta).reshape(32, T).detach()
            z_new.requires_grad_(True)
            g_new = flow_step_forward(z_new, dav, fi) - z_out
            new_err = g_new.abs().max().item()
            if new_err < err:
                break
            alpha *= 0.5
        
        z_in = z_new.detach()
    
    return z_in

# Test with the actual latent from the encoder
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
print(f'Pre-flow z: shape={z.shape}, range=[{z.min():.4f}, {z.max():.4f}]')

# Flow forward
z_flow = z.squeeze(0)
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

inv_err = (z_pre - z.squeeze(0)).abs().max()
print(f'Flow inverse: recovery err={inv_err:.6f}')
