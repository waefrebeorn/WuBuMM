#!/usr/bin/env python3
"""
test_vocoder_python.py — Test the vocoder with correct weights from vocoder safetensors.
This uses the DAC-style architecture from the official implementation.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from safetensors import safe_open

VC_PATH = "D:/1aivoice/WuBuMM/models/MiniMax-Music3/vocoder/diffusion_pytorch_model.safetensors"

def load_wn_weight(st, prefix):
    """Load weight-normalized weight: w = g * v / ||v||"""
    g = st.get_tensor(f"{prefix}.weight_g").numpy()
    v = st.get_tensor(f"{prefix}.weight_v").numpy()
    b = st.get_tensor(f"{prefix}.bias").numpy()
    out_ch = g.shape[0]
    g = g.reshape(out_ch, 1, 1)
    v_norm = np.linalg.norm(v.reshape(out_ch, -1), axis=1, keepdims=True).reshape(out_ch, 1, 1)
    w = g * v / (v_norm + 1e-12)
    return w.astype(np.float32), b.astype(np.float32)

def load_snake_alpha(st, key):
    return st.get_tensor(key).numpy().astype(np.float32).flatten()

def test_vocoder():
    with safe_open(VC_PATH, framework="pt") as st:
        keys = sorted(st.keys())
        print(f"Vocoder keys: {len(keys)}")
        
        # Load weights
        # dec_in_proj is NOT weight-normalized (it's a simple 1x1 conv)
        dec_in_w = st.get_tensor("dec_in_proj.weight").numpy().astype(np.float32)
        dec_in_b = st.get_tensor("dec_in_proj.bias").numpy().astype(np.float32)
        conv_in_w, conv_in_b = load_wn_weight(st, "conv_in")
        conv_out_w, conv_out_b = load_wn_weight(st, "conv_out")
        snake_out_a = load_snake_alpha(st, "snake_out.alpha")
        
        blocks = []
        for s in range(4):
            block = {}
            block['snake_a'] = load_snake_alpha(st, f"blocks.{s}.snake1.alpha")
            block['up_w'], block['up_b'] = load_wn_weight(st, f"blocks.{s}.conv_t1")
            block['res'] = []
            for r in range(3):
                res = {}
                res['snake1_a'] = load_snake_alpha(st, f"blocks.{s}.res_unit{r+1}.snake1.alpha")
                res['snake2_a'] = load_snake_alpha(st, f"blocks.{s}.res_unit{r+1}.snake2.alpha")
                res['c1_w'], res['c1_b'] = load_wn_weight(st, f"blocks.{s}.res_unit{r+1}.conv1")
                res['c2_w'], res['c2_b'] = load_wn_weight(st, f"blocks.{s}.res_unit{r+1}.conv2")
                block['res'].append(res)
            blocks.append(block)
        
        # Test with random input
        # Vocoder expects 128-channel input (64 per stereo channel)
        for scale in [1.0, 0.1, 0.01]:
            z = torch.randn(1, 128, 4) * scale
            
            # Split into stereo channels
            z_left = z[:, :64, :]  # [1, 64, T]
            
            # dec_in_proj: 64 → 1024
            x = F.conv1d(z_left, torch.from_numpy(dec_in_w), torch.from_numpy(dec_in_b))
            
            # conv_in: 1024 → 1536, k=7, pad=3
            x = F.conv1d(x, torch.from_numpy(conv_in_w), torch.from_numpy(conv_in_b), padding=3)
            
            T = x.shape[2]
            
            # 4 upsample blocks
            for s in range(4):
                stride = [8, 8, 4, 2][s]
                C_in = 1536 // (2**s)
                C_out = 1536 // (2**(s+1))
                
                # Snake activation
                a = torch.from_numpy(blocks[s]['snake_a'][:C_in])
                x = x + (1/(a.unsqueeze(0).unsqueeze(2) + 1e-9)) * torch.sin(a.unsqueeze(0).unsqueeze(2) * x)**2
                
                # ConvTranspose1d
                k = 2 * stride
                pad = (stride + 1) // 2
                x = F.conv_transpose1d(x, torch.from_numpy(blocks[s]['up_w']), 
                                      torch.from_numpy(blocks[s]['up_b']), 
                                      stride=stride, padding=pad)
                
                # 3 residual units
                for r in range(3):
                    res = x.clone()
                    dilation = [1, 3, 9][r]
                    pad_r = (7 - 1) * dilation // 2
                    
                    # Snake → Conv7(dilated) → Snake → Conv1
                    a1 = torch.from_numpy(blocks[s]['res'][r]['snake1_a'][:C_out])
                    x = x + (1/(a1.unsqueeze(0).unsqueeze(2) + 1e-9)) * torch.sin(a1.unsqueeze(0).unsqueeze(2) * x)**2
                    x = F.conv1d(x, torch.from_numpy(blocks[s]['res'][r]['c1_w']),
                               torch.from_numpy(blocks[s]['res'][r]['c1_b']), padding=pad_r, dilation=dilation)
                    
                    a2 = torch.from_numpy(blocks[s]['res'][r]['snake2_a'][:C_out])
                    x = x + (1/(a2.unsqueeze(0).unsqueeze(2) + 1e-9)) * torch.sin(a2.unsqueeze(0).unsqueeze(2) * x)**2
                    x = F.conv1d(x, torch.from_numpy(blocks[s]['res'][r]['c2_w']),
                               torch.from_numpy(blocks[s]['res'][r]['c2_b']))
                    
                    # Residual add
                    x = x + res
            
            # Final snake + conv_out + tanh
            a_out = torch.from_numpy(snake_out_a)
            x = x + (1/(a_out.unsqueeze(0).unsqueeze(2) + 1e-9)) * torch.sin(a_out.unsqueeze(0).unsqueeze(2) * x)**2
            x = F.conv1d(x, torch.from_numpy(conv_out_w), torch.from_numpy(conv_out_b), padding=3)
            x = torch.tanh(x)
            
            print(f"Scale {scale}: output=[{x.min():.4f}, {x.max():.4f}] shape={tuple(x.shape)} NaN={torch.isnan(x).sum().item()}")

if __name__ == "__main__":
    test_vocoder()
