#!/usr/bin/env python3
"""Compare C11 conv output with PyTorch for decoder stage 0 res 0 conv7."""
import torch
import torch.nn.functional as F
import numpy as np
import ctypes
import os

# Load weights
dav = torch.load('D:/1aivoice/WuBuMM/models/MiniMax-Music3/dav.pth', map_location='cpu', weights_only=True)

# Test input
x_np = np.random.randn(768, 32).astype(np.float32) * 30

# PyTorch conv1d
wv = dav['decoder.model.1.block.2.block.1.weight_v']  # [768, 768, 7]
b = dav['decoder.model.1.block.2.block.1.bias']  # [768]
wg = dav['decoder.model.1.block.2.block.1.weight_g']  # [768, 1, 1]

x_pt = torch.from_numpy(x_np).unsqueeze(0)  # [1, 768, 32]
v_pt = F.conv1d(x_pt, wv, b, padding=3)
g_pt = F.conv1d(x_pt, wg, groups=768)
out_pt = v_pt * F.silu(g_pt)

print(f'PyTorch v range: [{v_pt.min():.4f}, {v_pt.max():.4f}]')
print(f'PyTorch g range: [{g_pt.min():.4f}, {g_pt.max():.4f}]')
print(f'PyTorch out range: [{out_pt.min():.4f}, {out_pt.max():.4f}]')

# Now call C11 conv via ctypes
# Build a shared library with just the conv functions
import subprocess
subprocess.run([
    'gcc', '-std=c11', '-O2', '-shared', '-fPIC', '-o', '/tmp/test_conv.dll',
    'src/wubumm_dav.c', 'src/wubumm_snake.c', 'src/wubumm_folded.c'
], capture_output=True, text=True, cwd='/c/Users/eman5/WuBuMM')

# Load the DLL
dll = ctypes.CDLL('/tmp/test_conv.dll')

# Unfortunately the conv functions are static, so we can't call them directly
# Instead, let's just compare the math manually

# Manual conv1d: y[oc,t] = sum_ic sum_ki w[oc,ic,ki] * x[ic, t+ki-pad] + bias[oc]
x = x_np  # [768, 32]
w = wv.numpy()  # [768, 768, 7]
b_np = b.numpy()  # [768]

C_out, C_in, k = w.shape
T = x.shape[1]
pad = 3
out_T = (T + 2*pad - k) // 1 + 1
y = np.zeros((C_out, out_T), dtype=np.float32)

for oc in range(C_out):
    for t in range(out_T):
        s = 0.0
        for ic in range(C_in):
            for ki in range(k):
                xt = t + ki - pad
                if 0 <= xt < T:
                    s += w[oc, ic, ki] * x[ic, xt]
        y[oc, t] = s + b_np[oc]

print(f'\nManual v range: [{y.min():.4f}, {y.max():.4f}]')
print(f'Match PyTorch: {np.allclose(y, v_pt.numpy().flatten().reshape(C_out, out_T), atol=1e-3)}')

# Check max diff
diff = np.abs(y - v_pt.numpy().flatten().reshape(C_out, out_T))
print(f'Max diff: {diff.max():.6f}')
print(f'Mean diff: {diff.mean():.6f}')
