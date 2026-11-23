#!/usr/bin/env python3
"""Independent 1:1 DiT block oracle in PyTorch, from MiniMax-H3 spec.

Consumes dumps from h3vk2_safetensors_v2.c (block input/full output, per-block
AdaLN params, rotary table) and recomputes block 0 with torch ops from the
safetensors weights. No numpy mirror of the C math is used.
"""
import os
import numpy as np
import torch
from safetensors import safe_open

MODEL = r"D:\code\Wan2GP\models\minimax_h3\MiniMax-H3-FL2VA-pruned_rank8_int8_convrot.safetensors"
H, IH, FD, HD, NH, EPS, BLK = 5376, 7168, 14336, 128, 56, 1e-5, int(os.environ.get("H3_BLOCK", "0"))
DT = torch.float64 if os.environ.get("H3_F64") else torch.float32
SPEC_GEMM = bool(os.environ.get("H3_SPEC_GEMM"))


def gemm(a, b):
    """F32 GEMM in the Vulkan tiled shader's exact sequential-K order."""
    if not SPEC_GEMM:
        return a @ b.T
    out = torch.zeros(a.shape[0], b.shape[0], dtype=a.dtype)
    for k in range(a.shape[1]):
        out += a[:, k:k+1] * b[:, k:k+1].T
    return out


def load():
    st = safe_open(MODEL, framework="pt", device="cpu")
    def t(name):
        return st.get_tensor(name)
    def i8(name, shape):
        return t(name).view(torch.int8).to(torch.float32).reshape(shape)
    def deq(name, scale, shape):
        return i8(name, shape) * t(scale).to(torch.float32).reshape(-1, 1)
    p = f"blocks.{BLK}."
    w = {
        "qkv": deq(p+"attn.qkv_proj.weight", p+"attn.qkv_proj.weight_scale", (3*IH, H)),
        "out": deq(p+"attn.out_proj.weight", p+"attn.out_proj.weight_scale", (H, IH)),
        "fc1": deq(p+"mlp.fc1.weight", p+"mlp.fc1.weight_scale", (2*FD, H)),
        "fc2": deq(p+"mlp.fc2.weight", p+"mlp.fc2.weight_scale", (H, FD)),
        "n1": t(p+"norm1.weight").float(), "n2": t(p+"norm2.weight").float(),
        "nq": t(p+"attn.q_norm.weight").float(), "nk": t(p+"attn.k_norm.weight").float(),
    }
    adp = os.environ.get("H3_PI3_ADAPTER")
    if adp:
        aw = safe_open(adp, framework="pt", device="cpu")
        scale = float(os.environ.get("H3_PI3_SCALE", "1.0"))
        def merge(name, key, rank):
            a = aw.get_tensor(f"blocks.{BLK}.{name}.lora_A.weight").float()
            b = aw.get_tensor(f"blocks.{BLK}.{name}.lora_B.weight").float()
            w[key] += scale * (b @ a)
        merge("attn.out_proj", "out", 64)
        merge("mlp.fc1", "fc1", 64)
        merge("mlp.fc2", "fc2", 64)
        print("pi3 oracle: merged LoRA for block", BLK)
    if DT == torch.float64:
        for k in w: w[k] = w[k].double()
    return w


def qknorm(x, w):
    """Exact CPU QK path: 1/sqrtf(mean+1e-5), then (x*nq)*w in that order."""
    sq = (x * x).sum(-1, keepdim=True) / float(x.shape[-1]) + 1e-5
    nq = 1.0 / torch.sqrt(sq)
    return (x * nq) * w


def norm_generic(x, w):
    """Bit-order match of rmsnorm_generic.comp: 256-lane tree sum, sqrt, eps 1e-6."""
    h = x.shape[1]
    sums = torch.zeros(x.shape[0], 256, dtype=x.dtype)
    for lid in range(256):
        sums[:, lid] = (x[:, lid::256] ** 2).sum(1)
    s = sums[:, :256]
    for stride in [128, 64, 32, 16, 8, 4, 2, 1]:
        s[:, :stride] += s[:, stride:2*stride]
    denom = torch.sqrt(s[:, :1] / float(h) + 1e-6)
    return (x / denom) * w


def modulate(x, scale, shift):
    return x * (1.0 + scale) + shift


def rope(v, cs):
    out = v.clone()
    c = cs[:, :48].unsqueeze(1)
    s = cs[:, 48:].unsqueeze(1)
    a, b = v[..., :48], v[..., 48:96]
    out[..., :48] = a*c - b*s
    out[..., 48:96] = a*s + b*c
    return out


def main():
    w = load()
    x = torch.from_numpy(np.fromfile("build/c_block_input_full.bin", np.float32).reshape(-1, H))
    cs = torch.from_numpy(np.fromfile("build/c_cos_sin.bin", np.float32).reshape(-1, 96))
    p = torch.from_numpy(np.fromfile("build/c_block_params.bin", np.float32).reshape(3, 6, H)).to(DT)
    x, cs = x.to(DT), cs.to(DT)
    N, S = x.shape[0], 100
    runs = [(0, S, 1), (S, N, 0)]  # text=run1, video=run0

    def mod(src, sh, sc):
        out = torch.empty_like(src)
        for a, b, r in runs:
            out[a:b] = rms(src[a:b], w["n1" if sh is p else "n2"]) * (1 + sc[r]) + sh[r]
        return out

    # Attention
    sh1, sc1, g1 = p[:, 0], p[:, 1], p[:, 2]
    h = torch.empty_like(x)
    for a, b, r in runs:
        h[a:b] = modulate(norm_generic(x[a:b], w["n1"]), sc1[r], sh1[r])
    qkv = gemm(h, w["qkv"])
    q, k, v = qkv.split(IH, dim=-1)
    qkv[:784, :IH].numpy().tofile("build/ind_q.bin")
    q = torch.stack([qknorm(q.view(N, NH, HD)[:, i], w["nq"]) for i in range(NH)], 1).reshape(N, IH)
    k = torch.stack([qknorm(k.view(N, NH, HD)[:, i], w["nk"]) for i in range(NH)], 1).reshape(N, IH)
    q = rope(q.view(N, NH, HD), cs).view(N, IH)
    k = rope(k.view(N, NH, HD), cs).view(N, IH)
    q[:784].numpy().tofile("build/ind_q_rope.bin")
    qh = q.view(N, NH, HD).transpose(0, 1)
    kh = k.view(N, NH, HD).transpose(0, 1)
    vh = v.view(N, NH, HD).transpose(0, 1)
    if os.environ.get("H3_EXPLICIT_ATTN"):
        sc = (qh @ kh.transpose(-1, -2)) * (HD ** -0.5)
        att = torch.softmax(sc, dim=-1) @ vh
    else:
        att = torch.nn.functional.scaled_dot_product_attention(qh, kh, vh)
    att[:, :784].transpose(0, 1).reshape(784, IH).numpy().tofile("build/ind_att.bin")
    att = gemm(att.transpose(0, 1).reshape(N, IH), w["out"])
    att[:784].numpy().tofile("build/ind_out.bin")
    x1 = torch.empty_like(x)
    for a, b, r in runs:
        x1[a:b] = x[a:b] + g1[r] * att[a:b]
    x1[:784].numpy().tofile("build/ind_res1.bin")

    # MLP
    sh2, sc2, g2 = p[:, 3], p[:, 4], p[:, 5]
    h2 = torch.empty_like(x1)
    for a, b, r in runs:
        h2[a:b] = modulate(norm_generic(x1[a:b], w["n2"]), sc2[r], sh2[r])
    h2.numpy().tofile("build/ind_h2.bin")
    f = gemm(h2, w["fc1"])
    g, up = f.split(FD, dim=-1)
    mlp = gemm(torch.nn.functional.silu(g) * up, w["fc2"])
    f[:784, :FD].numpy().tofile("build/ind_ffn_gate.bin")
    f[:784, FD:].numpy().tofile("build/ind_ffn_up.bin")
    mlp.numpy().tofile("build/ind_ffn_down.bin")
    y = torch.empty_like(x1)
    for a, b, r in runs:
        y[a:b] = x1[a:b] + g2[r] * mlp[a:b]

    y.numpy().tofile("build/ind_block_out.bin")
    ref = torch.from_numpy(np.fromfile("build/c_block0_output.bin", np.float32).reshape(-1, H))
    cos = float((y*ref).sum() / (y.norm()*ref.norm()))
    print(f"block {BLK}: tokens={N} cos={cos:.12f} maxdiff={float((y-ref).abs().max()):.6f} "
          f"rms={float(y.norm()/np.sqrt(y.numel())):.4f} ref={float(ref.norm()/np.sqrt(ref.numel())):.4f}")


if __name__ == "__main__":
    main()
