#!/usr/bin/env python3
"""Compare C11 decoder output with PyTorch for one residual block."""
import torch
import torch.nn.functional as F
import numpy as np
import ctypes
import tempfile
import os

dav = torch.load('D:/1aivoice/WuBuMM/models/MiniMax-Music3/dav.pth', map_location='cpu', weights_only=True)

# Create test input: [1, 768, 32] with values ~±30
x_np = np.random.randn(1, 768, 32).astype(np.float32) * 30

# === PyTorch reference ===
def snake(x, alpha):
    return x + (1.0/alpha) * torch.sin(alpha*x)**2

def gated_conv(x, wv, wg, b, pad=3):
    v = F.conv1d(x, wv, b, padding=pad)
    g = F.conv1d(x, wg, groups=x.shape[1])
    if g.shape[2] > v.shape[2]:
        g = g[:, :, :v.shape[2]]
    return v * F.silu(g)

# Decoder stage 0, res block 0
alpha1 = dav['decoder.model.1.block.2.block.0.alpha']  # [1, 768, 1]
wv1 = dav['decoder.model.1.block.2.block.1.weight_v']  # [768, 768, 7]
wg1 = dav['decoder.model.1.block.2.block.1.weight_g']  # [768, 1, 1]
b1 = dav['decoder.model.1.block.2.block.1.bias']
alpha2 = dav['decoder.model.1.block.2.block.2.alpha']
wv2 = dav['decoder.model.1.block.2.block.3.weight_v']  # [768, 768, 1]
wg2 = dav['decoder.model.1.block.2.block.3.weight_g']  # [768, 1, 1]
b2 = dav['decoder.model.1.block.2.block.3.bias']

x_pt = torch.from_numpy(x_np)
residual = x_pt.clone()

x_pt = snake(x_pt, alpha1)
x_pt = gated_conv(x_pt, wv1, wg1, b1, pad=3)
x_pt = snake(x_pt, alpha2)
x_pt = gated_conv(x_pt, wv2, wg2, b2, pad=0)
x_pt = x_pt + residual

print(f'PyTorch decoder res block 0 output:')
print(f'  range: [{x_pt.min():.4f}, {x_pt.max():.4f}]')
print(f'  mean abs: {x_pt.abs().mean():.4f}')

# === C11 reference (manual computation) ===
def snake_c11(x, alpha):
    # x: [C, T], alpha: [C]
    C, T = x.shape
    alpha = alpha.reshape(C)
    out = np.zeros_like(x)
    for c in range(C):
        for t in range(T):
            xt = x[c, t]
            out[c, t] = xt + (1.0/alpha[c]) * np.sin(alpha[c]*xt)**2
    return out

def gated_conv_c11(x, wv, wg, b, pad=3):
    # x: [C, T], wv: [C, C, k], wg: [C], b: [C]
    C, T = x.shape
    C_out, _, k = wv.shape
    out_T = (T + 2*pad - k) + 1
    v = np.zeros((C_out, out_T), dtype=np.float32)
    g = np.zeros((C_out, out_T), dtype=np.float32)
    
    for oc in range(C_out):
        for t in range(out_T):
            s_v = 0.0
            s_g = 0.0
            for ic in range(C):
                for ki in range(k):
                    xt = t + ki - pad
                    if 0 <= xt < T:
                        s_v += wv[oc, ic, ki] * x[ic, xt]
                        s_g += wg[oc] * x[ic, xt]  # Wrong! Gate is per-channel
            v[oc, t] = s_v + b[oc]
            g[oc, t] = s_g
    
    # Gate: silu(g) per channel
    g = 1.0 / (1.0 + np.exp(-g))
    return v * g

# Wait - the gate is per-channel scaling: g[c] = wg[c] * x[c,t]
# Not a full conv! Let me fix:
def gated_conv_c11_correct(x, wv, wg, b, pad=3):
    C, T = x.shape
    C_out, _, k = wv.shape
    out_T = (T + 2*pad - k) + 1
    v = np.zeros((C_out, out_T), dtype=np.float32)
    
    for oc in range(C_out):
        for t in range(out_T):
            s = 0.0
            for ic in range(C):
                for ki in range(k):
                    xt = t + ki - pad
                    if 0 <= xt < T:
                        s += wv[oc, ic, ki] * x[ic, xt]
            v[oc, t] = s + b[oc]
    
    # Gate: per-channel scaling then silu
    # wg shape: [C_out, 1, 1] -> squeeze to [C_out]
    wg_flat = wg.squeeze()
    g = np.zeros((C_out, out_T), dtype=np.float32)
    for oc in range(C_out):
        for t in range(out_T):
            # Gate input is x[oc, t] (same channel)
            if oc < C and t < T:
                g[oc, t] = wg_flat[oc] * x[oc, t]
    
    g = 1.0 / (1.0 + np.exp(-g))
    return v * g

x_c11 = x_np[0]  # [768, 32]
residual_c11 = x_c11.copy()

alpha1_np = alpha1.numpy().squeeze()  # [768]
alpha2_np = alpha2.numpy().squeeze()
wv1_np = wv1.numpy()
wg1_np = wg1.numpy()
b1_np = b1.numpy()
wv2_np = wv2.numpy()
wg2_np = wg2.numpy()
b2_np = b2.numpy()

x_c11 = snake_c11(x_c11, alpha1_np)
x_c11 = gated_conv_c11_correct(x_c11, wv1_np, wg1_np, b1_np, pad=3)
x_c11 = snake_c11(x_c11, alpha2_np)
x_c11 = gated_conv_c11_correct(x_c11, wv2_np, wg2_np, b2_np, pad=0)
x_c11 = x_c11 + residual_c11

print(f'\\nC11 manual decoder res block 0 output:')
print(f'  range: [{x_c11.min():.4f}, {x_c11.max():.4f}]')
print(f'  mean abs: {np.abs(x_c11).mean():.4f}')

# Compare
diff = np.abs(x_pt.numpy().flatten() - x_c11.flatten())
print(f'\\nMax diff: {diff.max():.6f}')
print(f'Mean diff: {diff.mean():.6f}')
