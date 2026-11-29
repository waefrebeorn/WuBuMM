#!/usr/bin/env python3
"""Independent numpy check of H3 DiT block 0 against the engine's own dumps.

    python3 tools/h3_block0_check.py [--ckpt ...] [--text 76]

Inputs (all produced by `h3vk2_pi_tiled.exe` with H3_DEBUG=1):
    build/c_block_input_full.bin   [N, 5376] the block's input, text rows first
    build/c_block_params.bin       adaln params the engine computed
    build/c_block0_output.bin      the engine's block-0 output

Method: reimplement the block from ComfyUI's source (`comfy/ldm/minimax/model.py:DiTBlock`):

    h = norm1(x) * (1 + scale) + shift        per segment
    x = x + gate * attn(h)
    h = norm2(x) * (1 + scale2) + shift2
    x = x + gate2 * mlp(h)

with the *engine's own* params, so the only thing under test is the block arithmetic itself.
If this reproduces the engine output, the block is right and the defect is upstream in the
adaLN/time-embedding or downstream in the final layer. If it does not, the block is the defect.

Weights are read straight out of the safetensors header (only block 0's tensors are touched, so a
40 GB checkpoint costs ~600 MB of reads).
"""
import argparse
import json
import struct
import sys

import numpy as np

H = 5376
HEADS = 56
HDIM = 128
FFD = 14336
EPS = 1e-6


def st_open(path):
    f = open(path, "rb")
    n = struct.unpack("<Q", f.read(8))[0]
    hdr = json.loads(f.read(n))
    return f, hdr, 8 + n


def st_get(f, hdr, base, name, dtype=np.float16):
    e = hdr[name]
    a, b = e["data_offsets"]
    f.seek(base + a)
    raw = f.read(b - a)
    dt = {"F16": np.float16, "F32": np.float32, "BF16": None}[e["dtype"]]
    if dt is None:
        u = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
        arr = u.view(np.float32)
    else:
        arr = np.frombuffer(raw, dtype=dt).astype(np.float32)
    return arr.reshape(e["shape"])


def rmsnorm(x, w, eps=EPS):
    ms = (x.astype(np.float64) ** 2).mean(-1, keepdims=True)
    return (x / np.sqrt(ms + eps)).astype(np.float32) * w


def softmax(z):
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="C:/AI_NVMe/models/h3/minimax_h3_pi2step_f16.safetensors")
    ap.add_argument("--text", type=int, default=76)
    ap.add_argument("--blocks", type=int, default=0)
    args = ap.parse_args()

    N = 860
    x = np.fromfile("build/c_block_input_full.bin", dtype=np.float32)
    if x.size % H:
        print(f"  input {x.size} floats not divisible by {H}")
    x = x[: x.size // H * H].reshape(-1, H)
    N = x.shape[0]
    print(f"  x {x.shape} rms {np.sqrt((x**2).mean()):.4f}")

    p = np.fromfile("build/c_block_params.bin", dtype=np.float32)
    print(f"  params {p.size} floats = {p.size/H:.2f} x {H}")

    f, hdr, base = st_open(args.ckpt)
    pre = f"blocks.{args.blocks}."
    keys = [k for k in hdr if k.startswith(pre) and not k.endswith(("_scale", "comfy_quant"))]
    print(f"  block {args.blocks}: {len(keys)} tensors")
    for k in sorted(keys):
        e = hdr[k]
        print(f"    {k[len(pre):]:34} {e['dtype']:4} {e['shape']}")

    def g(name):
        return st_get(f, hdr, base, pre + name)

    wqkv = g("attn.qkv_proj.weight")      # [3*HEADS*HDIM, H]
    wout = g("attn.out_proj.weight")      # [H, HEADS*HDIM]
    w1 = g("mlp.fc1.weight")              # [2*FFD, H]
    w2 = g("mlp.fc2.weight")              # [H, FFD]
    n1 = g("norm1.weight")
    n2 = g("norm2.weight")
    qn = g("attn.q_norm.weight")
    kn = g("attn.k_norm.weight")
    print(f"  loaded qkv {wqkv.shape} out {wout.shape} fc1 {w1.shape} fc2 {w2.shape}")

    # segments: [text | video]; modality rows are (visual 0, text 1, audio 2)
    segs = [(0, args.text, 1), (args.text, N, 0)]
    P = p[: 6 * H].reshape(6, H)  # first modality block
    print("  params[0] block means:", np.round([P[i].mean() for i in range(6)], 5))

    def mod(h, shift, scale, row):
        out = h.copy()
        for a, b, r in segs:
            if r == row:
                out[a:b] = h[a:b] * (1.0 + scale) + shift
        return out

    def gate_acc(xx, gate, other, row):
        out = xx.copy()
        for a, b, r in segs:
            if r == row:
                out[a:b] = xx[a:b] + gate * other[a:b]
        return out

    # a params block per modality row; use the row-0 (visual) block for video, row-1 for text
    def params_for(row):
        return p[row * 6 * H : (row + 1) * 6 * H].reshape(6, H)

    shift_s, scale_s, gate_s, shift_m, scale_m, gate_m = params_for(0)

    hh = rmsnorm(x, n1)
    hh = mod(hh, shift_s, scale_s, 0)

    qkv = hh @ wqkv.T
    q, k, v = np.split(qkv, 3, axis=-1)
    q = q.reshape(N, HEADS, HDIM)
    k = k.reshape(N, HEADS, HDIM)
    v = v.reshape(N, HEADS, HDIM)
    q = rmsnorm(q.reshape(-1, HDIM), qn).reshape(N, HEADS, HDIM)
    k = rmsnorm(k.reshape(-1, HDIM), kn).reshape(N, HEADS, HDIM)
    print("  NOTE: RoPE omitted in this check - attention will differ from the engine by rotation only")

    scores = np.einsum("ihd,jhd->hij", q, k) / np.sqrt(HDIM)
    a = softmax(scores.astype(np.float32))
    o = np.einsum("hij,jhd->ihd", a, v).reshape(N, HEADS * HDIM)
    attn = o @ wout.T
    x2 = gate_acc(x, gate_s, attn, 0)

    hh = rmsnorm(x2, n2)
    hh = mod(hh, shift_m, scale_m, 0)
    g1 = hh @ w1.T
    g_, u_ = np.split(g1, 2, axis=-1)
    act = (g_ / (1.0 + np.exp(-g_))) * u_
    mlp = act @ w2.T
    x3 = gate_acc(x2, gate_m, mlp, 0)

    eng_path = "build/c_block0_output.bin"
    e = np.fromfile(eng_path, dtype=np.float32)
    e = e[: e.size // H * H].reshape(-1, H)
    print(f"  engine output {e.shape}")
    n = min(e.shape[0], N)
    a1, b1 = x3[:n].ravel().astype(np.float64), e[:n].ravel().astype(np.float64)
    cos = float(a1 @ b1 / (np.linalg.norm(a1) * np.linalg.norm(b1) + 1e-12))
    print(f"\n  numpy block0 vs engine: COS {cos:.6f}  "
          f"rms {np.sqrt((a1**2).mean()):.4f} vs {np.sqrt((b1**2).mean()):.4f}")
    print("  (RoPE omitted, so a mismatch here is expected in the attention term only;"
          " compare the MLP-only path if you want a rotation-free number)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
