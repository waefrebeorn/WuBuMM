#!/usr/bin/env python3
"""Test DAV decoder layer by layer against C implementation."""
import torch
import torch.nn.functional as F
import numpy as np
import ctypes
import os

MODEL_DIR = r"D:/1aivoice/WuBuMM/models/MiniMax-Music3"
DAV_PATH = os.path.join(MODEL_DIR, "dav.pth")
WEIGHT_DIR = os.path.join(os.path.dirname(__file__), "..", "build", "dav_weights")

def load_dav():
    return torch.load(DAV_PATH, map_location="cpu", weights_only=True)

def test_decoder_layer(dav):
    """Test decoder one layer at a time."""
    T = 2
    
    # Create a small test input
    z = torch.randn(64, T) * 0.1
    
    # Load weights as numpy for C comparison
    def wn(name):
        return np.fromfile(os.path.join(WEIGHT_DIR, name), dtype=np.float32)
    
    # dec_in_proj: 64 -> 1024
    dec_in_w = wn("dec_in_proj_weight.bin").reshape(1024, 64, 1)
    dec_in_b = wn("dec_in_proj_bias.bin")
    x_np = np.zeros((1024, T), dtype=np.float32)
    for oc in range(1024):
        for t in range(T):
            s = dec_in_b[oc]
            for ic in range(64):
                s += dec_in_w[oc, ic, 0] * z[ic, t]
            x_np[oc, t] = s
    
    x = F.conv1d(z.unsqueeze(0), dav['dec_in_proj.weight'], dav['dec_in_proj.bias']).squeeze(0)
    print(f"dec_in_proj: PyTorch [{x.min():.4f}, {x.max():.4f}], C [{x_np.min():.4f}, {x_np.max():.4f}]")
    
    # model.0: gated conv(1024->1536, k=7, pad=3)
    d0_wv = wn("decoder_model_0_weight_v.bin").reshape(1536, 1024, 7)
    d0_wg = wn("decoder_model_0_weight_g.bin")  # [1536]
    d0_b = wn("decoder_model_0_bias.bin")
    
    # PyTorch
    v = F.conv1d(x.unsqueeze(0), dav['decoder.model.0.weight_v'], dav['decoder.model.0.bias'], padding=3)
    g = torch.sigmoid(dav['decoder.model.0.weight_g'].squeeze())
    out_torch = (v * g.unsqueeze(1)).squeeze(0)
    
    # C (per-channel scaling)
    out_c = np.zeros((1536, T), dtype=np.float32)
    for oc in range(1536):
        for t in range(T):
            s = d0_b[oc]
            for ic in range(1024):
                for ki in range(7):
                    xt = t + ki - 3
                    if 0 <= xt < T:
                        s += d0_wv[oc, ic, ki] * x_np[ic, xt]
            out_c[oc, t] = s
    # Apply gate
    for oc in range(1536):
        gate = 1.0 / (1.0 + np.exp(-d0_wg[oc]))
        out_c[oc, :] *= gate
    
    print(f"model.0: PyTorch [{out_torch.min():.4f}, {out_torch.max():.4f}], C [{out_c.min():.4f}, {out_c.max():.4f}]")
    
    # Compare
    diff = np.abs(out_torch.numpy() - out_c).max()
    print(f"model.0 max diff: {diff:.6f}")

def main():
    dav = load_dav()
    test_decoder_layer(dav)

if __name__ == "__main__":
    main()
