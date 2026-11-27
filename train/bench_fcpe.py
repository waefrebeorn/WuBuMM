#!/usr/bin/env python
"""
bench_fcpe_vs_rmvpe.py - FCPE vs current pitch path: speed + f0 parity.
Run on GPU when free. Compares against our RMVPE timings (4.93s per chunk f0 stage).
Parity gate: voiced-frame f0 correlation >= 0.98 vs FCPE reference is NOT the bar;
the real gate is downstream mel-corr after generator swap (skill: quality_gate.py).
This bench only measures raw extractor speed + basic sanity.
"""
import os, time, torch, numpy as np, sys
sys.path.insert(0, 'E:/engines/FCPE')
from torchfcpe import spawn_bundled_infer_model

device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = spawn_bundled_infer_model(device)

# synthetic 22.5s test signal at 16k (matches RVC pipeline sr)
sr = 16000
wav = (0.1 * np.sin(2*np.pi*220*np.arange(sr*225/10)/sr)).astype(np.float32)
t = torch.from_numpy(wav).unsqueeze(0)

# warmup
_ = model.infer(t, sr=16000, hop_size=160, f0_min=50, f0_max=1100)
if device == 'cuda': torch.cuda.synchronize()
N = 20
t0 = time.time()
for _ in range(N):
    f0 = model.infer(t, sr=16000, hop_size=160, f0_min=50, f0_max=1100)
if device == 'cuda': torch.cuda.synchronize()
dt = (time.time()-t0)/N
print(f'FCPE f0 on 22.5s audio: {dt:.3f}s/pass')
print(f'RMVPE baseline (ours): ~4.93s/chunk-stage -> speedup ~{4.93/dt:.1f}x')
print(f'f0 frames: {f0.shape}, voiced frac: {(f0>0).float().mean().item():.2%}')
