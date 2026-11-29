#!/usr/bin/env python3
"""1:1 check of the engine's qk-norm + RoPE application (H3 DiT block 0).

    python3 tools/h3_qknorm_rope_check.py

Inputs written by h3vk2_pi_tiled.exe with H3_DEBUG=1:
    build/c_modulated.bin  the tensor the engine feeds the QKV GEMM (video rows, 784 x 5376)
    build/c_cos_sin.bin    the engine's RoPE table (verified 1:1 by tools/h3_rope_check.py)
    build/c_cuda_q.bin     q as it exists on the CUDA device after cuda_h3_qknorm_rope

Recomputes q = (modulated @ Wq^T) -> per-head RMSNorm(eps 1e-5) -> split-half RoPE with the
engine's own table, and demands cos >= 0.999999999 with max|d| at float32-accumulation level.

Use c_cuda_q, NOT c_q_post_rope: the latter is written only in the non-CUDA-interop branch and is a
stale leftover from another run - comparing against it produces a phantom 0.92 "rope is missing".
"""
import json
import struct
import sys

import numpy as np

H, IH, HEADS, HD, PAIR = 5376, 7168, 56, 128, 48
CKPT = "C:/AI_NVMe/models/h3/minimax_h3_pi2step_f16.safetensors"


def main():
    xm = np.fromfile("build/c_modulated.bin", dtype=np.float32).reshape(-1, H)
    N = xm.shape[0]
    f = open(CKPT, "rb")
    n = struct.unpack("<Q", f.read(8))[0]
    hdr = json.loads(f.read(n))
    base = 8 + n

    def get(name):
        e = hdr[name]
        a, b = e["data_offsets"]
        f.seek(base + a)
        raw = f.read(b - a)
        if e["dtype"] == "BF16":
            u = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
            return u.view(np.float32).reshape(e["shape"])
        if e["dtype"] == "F32":
            return np.frombuffer(raw, dtype=np.float32).reshape(e["shape"])
        return np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(e["shape"])

    wqkv = get("blocks.0.attn.qkv_proj.weight")
    qn = get("blocks.0.attn.q_norm.weight")

    q = (xm @ wqkv[:IH].T).reshape(N, HEADS, HD).astype(np.float32)
    ss = (q.astype(np.float64) ** 2).mean(-1, keepdims=True)
    q = (q * (1.0 / np.sqrt(ss + 1e-5))).astype(np.float32) * qn[None, None, :]

    cs = np.fromfile("build/c_cos_sin.bin", dtype=np.float32).reshape(-1, 96)
    c = cs[76:76 + N, :PAIR][:, None, :]
    s = cs[76:76 + N, PAIR:][:, None, :]
    a = q[:, :, :PAIR].copy()
    b = q[:, :, PAIR:96].copy()
    q[:, :, :PAIR] = a * c - b * s
    q[:, :, PAIR:96] = a * s + b * c

    eng = np.fromfile("build/c_cuda_q.bin", dtype=np.float32).reshape(-1, HEADS, HD)[76:76 + N]
    x = q.ravel().astype(np.float64)
    y = eng.ravel().astype(np.float64)
    cos = float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y)))
    rel = float(np.linalg.norm(x - y) / np.linalg.norm(y))
    mx = float(np.abs(q - eng).max())
    ok = cos >= 0.999999999 and rel < 1e-4
    print(f"  qknorm+rope vs c_cuda_q: cos {cos:.15f}  relL2 {rel:.2e}  max|d| {mx:.3e}  rows {N}")
    print("RESULT:", "1:1" if ok else "MISMATCH")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
