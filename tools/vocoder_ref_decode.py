#!/usr/bin/env python3
"""
vocoder_ref_decode.py — Faithful Python reference for the WuBuMM Flow-VAE vocoder
decoder (wubumm_vocoder.c), loading the SAME exported .bin weights the C engine
loads (build/vocoder_weights). Mirrors the C exactly:
  - dec_in_proj: conv1d latent[0:64] -> 1024, k=1
  - conv_in: conv1d 1024 -> 1536, k=7, pad=3 (weight [Cout,Cin,k])
  - 4 upsample blocks: Snake -> ConvTranspose1d(k=2*stride,pad=(stride+1)/2)
                         -> 3 res units (dilation 1,3,9): Snake->Conv7->Snake->Conv1
  - final Snake -> conv_out(k=7,pad=3) -> tanh
Dumps the decoded audio so the C consumer (tools/vocoder_c_block.c) can cosine-compare.
"""
import numpy as np, os, math

WD = os.environ.get("VOCODER_WEIGHTS", "E:/WuBuMM/build/vocoder_weights")
OUT = "build/vocoderref"
os.makedirs(OUT, exist_ok=True)

def load(name, n):
    a = np.fromfile(os.path.join(WD, name), dtype=np.float32)
    assert a.size == n, f"{name}: expected {n} got {a.size}"
    return a

def conv1d(x, w, b, Cin, Cout, k, stride, T, pad, dilation=1):
    # x: [Cin, T]; w: [Cout, Cin, k]; out [Cout, Tout]
    Tout = (T + 2*pad - dilation*(k-1) - 1)//stride + 1
    xp = np.zeros((Cin, T + 2*pad), dtype=np.float32)
    xp[:, pad:T+pad] = x
    # gather: Xg[ic, kk, t] = xp[ic, t*stride + kk*dilation]  -> xp places x at [pad,pad+T), so == x[ic, t*stride+kk*dilation-pad] (C's xt)
    Xg = np.zeros((Cin, k, Tout), dtype=np.float32)
    for kk in range(k):
        idx = np.arange(Tout)*stride + kk*dilation
        idx = np.clip(idx, 0, T + 2*pad - 1)
        Xg[:, kk, :] = xp[:, idx]   # [Cin, Tout] broadcast over kk
    # out[oc,t] = sum_{ic,kk} w[oc,ic,kk]*Xg[ic,kk,t]   (note: kernel dim is 'k' in BOTH)
    out = np.einsum('ock,ckt->ot', w, Xg, optimize=True) + b[:, None]
    return out.astype(np.float32)

def conv_transpose1d(x, w, b, Cin, Cout, k, stride, T, pad):
    # x: [Cin, T]; w: [Cin, Cout, k]; out [Cout, Tout]
    Tout = (T - 1)*stride - 2*pad + k
    Xg = np.zeros((Cin, k, Tout), dtype=np.float32)
    for kk in range(k):
        ti = np.arange(Tout) + pad - kk
        valid = (ti % stride == 0) & (ti // stride >= 0) & (ti // stride < T)
        tin = np.where(valid, ti // stride, 0)
        Xg[:, kk, :] = np.where(valid[None, :], x[:, tin], 0.0)
    out = np.einsum('iok,ikt->ot', w, Xg, optimize=True) + b[:, None]
    return out.astype(np.float32)

def snake(x, a, ch, T):
    y = np.zeros((ch, T), dtype=np.float32)
    for c in range(ch):
        ac = float(a[c])
        for t in range(T):
            xt = float(x[c, t])
            y[c, t] = xt + (1.0/ac) * (math.sin(ac*xt)**2)
    return y

def decode(latent, T):
    # latent: [128, T]; use first 64 channels (left)
    z = latent[:64, :].copy()  # [64, T]
    x = conv1d(z, load("dec_in_proj_weight.bin", 1024*64).reshape(1024,64,1),
               load("dec_in_proj_bias.bin", 1024), 64, 1024, 1, 1, T, 0)        # [1024, T]
    x = conv1d(x, load("conv_in_weight.bin", 1536*1024*7).reshape(1536,1024,7),
               load("conv_in_bias.bin", 1536), 1024, 1536, 7, 1, T, 3)          # [1536, T]
    ratios = [8, 8, 4, 2]
    for s in range(4):
        stride = ratios[s]
        Cin = 1536 // (1 << s)
        Cout = 1536 // (1 << (s+1))
        x = snake(x, load(f"blocks_{s}_snake1_alpha.bin", Cin), Cin, T)         # [Cin, T]
        k = 2*stride; pad = (stride+1)//2
        x = conv_transpose1d(x, load(f"blocks_{s}_conv_t1_weight.bin", Cin*Cout*k).reshape(Cin,Cout,k),
                              load(f"blocks_{s}_conv_t1_bias.bin", Cout), Cin, Cout, k, stride, T, pad)
        T = x.shape[1]
        for r in range(3):
            dilation = [1,3,9][r]
            res = x.copy()
            x = snake(x, load(f"blocks_{s}_res_unit{r+1}_snake1_alpha.bin", Cout), Cout, T)
            x = conv1d(x, load(f"blocks_{s}_res_unit{r+1}_conv1_weight.bin", Cout*Cout*7).reshape(Cout,Cout,7),
                       load(f"blocks_{s}_res_unit{r+1}_conv1_bias.bin", Cout), Cout, Cout, 7, 1, T, (7-1)*dilation//2, dilation)
            x = snake(x, load(f"blocks_{s}_res_unit{r+1}_snake2_alpha.bin", Cout), Cout, T)
            x = conv1d(x, load(f"blocks_{s}_res_unit{r+1}_conv2_weight.bin", Cout*Cout).reshape(Cout,Cout,1),
                       load(f"blocks_{s}_res_unit{r+1}_conv2_bias.bin", Cout), Cout, Cout, 1, 1, T, 0)
            for c in range(Cout):
                x[c] += res[c]
    x = snake(x, load("snake_out_alpha.bin", 96), 96, T)                       # [96, T]
    x = conv1d(x, load("conv_out_weight.bin", 1*96*7).reshape(1,96,7),
               load("conv_out_bias.bin", 1), 96, 1, 7, 1, T, 3)               # [1, T]
    out = np.tanh(x)                                                           # [1, T]
    return out.astype(np.float32)

if __name__ == "__main__":
    T = 8
    rng = np.random.RandomState(7)
    latent = (rng.randn(128, T).astype(np.float32) * 0.5)
    np.save(os.path.join(OUT, "latent.npy"), latent)
    latent.astype(np.float32).tofile(os.path.join(OUT, "latent.bin"))
    audio = decode(latent, T)  # [1, Tout]
    audio.astype(np.float32).tofile(os.path.join(OUT, "audio.bin"))
    print(f"ref audio: shape={audio.shape} range=[{audio.min():.4f},{audio.max():.4f}] Tout={audio.shape[1]}")
