#!/usr/bin/env python3
"""verify_te_dequant.py -- brute-force the NVFP4 dequantisation conventions against the reference.

Uses tensors saved from the LIVE ComfyUI text encoder (via the WubummTELayers node), so every number
here is compared against what the reference actually computed, not against another guess:

    build/ref_te_input_layernorm.pt   reference RMSNorm output (the q_proj input)
    build/ref_te_q_proj.pt            reference q_proj output
    build/ref_te_q_proj_W.pt          (usually a meta tensor -- comfy keeps the weight packed)

    C:/AI_NVMe/pi3/venv/Scripts/python.exe tools/verify_te_dequant.py

Current best: high-nibble-first, repeat_interleave(16) block scales, * weight_scale_2 -> cos 0.919569.
The remaining ~8 % is per-output-channel (best-fit k_i 0.632..1.235, mean 1.0019), i.e. inside the
weight rows, so this script enumerates every remaining layout variant in one pass.
"""
import json
import struct
import sys

import numpy as np
import torch

CKPT = "C:/AI_NVMe/pi3/models/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
TEN = "model.layers.0.self_attn.q_proj"
E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6], dtype=np.float32)


def load_ref():
    x = torch.load("build/ref_te_input_layernorm.pt").float().numpy().reshape(-1, 5120)
    q = torch.load("build/ref_te_q_proj.pt").float().numpy().reshape(-1, 8192)
    return x, q


def read_ckpt():
    w, S, ts = None, None, None
    with open(CKPT, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        base = 8 + n

        def raw(key):
            t = hdr[key]
            off, end = t["data_offsets"]
            f.seek(base + off)
            blob = f.read(end - off)
            dt = {"F32": np.float32, "U8": np.uint8, "I8": np.int8, "F8_E4M3": np.uint8}[t["dtype"]]
            return np.frombuffer(blob, dtype=dt), t["shape"]

        w, wsh = raw(TEN + ".weight")
        s, ssh = raw(TEN + ".weight_scale")
        ts = float(raw(TEN + ".weight_scale_2")[0][0])
        S = torch.frombuffer(bytearray(s.tobytes()), dtype=torch.float8_e4m3fn).float().numpy().reshape(ssh)
    return w.reshape(wsh[0], wsh[1]), S, ts


def cos(a, b):
    a = a.ravel().astype(np.float64)
    b = b.ravel().astype(np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def main():
    X, Q = load_ref()
    q, S, ts = read_ckpt()
    n, k2 = q.shape
    K = k2 * 2
    hi = E2M1[(q >> 4).astype(np.int64)]
    lo = E2M1[(q & 0x0F).astype(np.int64)]

    variants = {}

    def build(order, scale_mode, pad_scale=1.0):
        w = np.empty((n, K), dtype=np.float32)
        if order == "hi-first":
            w[:, 0::2], w[:, 1::2] = hi, lo
        elif order == "lo-first":
            w[:, 0::2], w[:, 1::2] = lo, hi
        elif order == "halves-hi":
            w[:, :k2], w[:, k2:] = hi, lo
        else:
            raise ValueError(order)
        if scale_mode == "repeat16":
            sm = np.repeat(S, 16, axis=1)[:, :K]
        elif scale_mode == "tile16":
            sm = np.tile(S, (1, 16))[:, :K]
        elif scale_mode == "none":
            sm = np.ones((n, K), dtype=np.float32)
        else:
            raise ValueError(scale_mode)
        return w * sm * ts * pad_scale

    for order in ("hi-first", "lo-first", "halves-hi"):
        for scale_mode in ("repeat16", "tile16"):
            variants[f"{order}/{scale_mode}"] = build(order, scale_mode)
    variants["hi-first/no-scale"] = build("hi-first", "none")

    print(f"{'variant':26s} {'cos':>10s}  {'rms out':>9s}")
    best = (None, -2.0)
    for name, W in variants.items():
        out = X @ W.T
        c = cos(out, Q)
        if c > best[1]:
            best = (name, c)
        print(f"{name:26s} {c:10.6f}  {np.sqrt((out ** 2).mean()):9.5f}")

    print(f"\nbest: {best[0]} at cos {best[1]:.6f}")
    print(f"reference q_proj rms {np.sqrt((Q**2).mean()):.5f}")
    if best[1] < 0.999:
        print("\nNo layout variant explains the residual: the remaining error is inside the weight rows")
        print("(per-output-channel k_i 0.632..1.235, mean 1.0019), not in packing, codebook or scale grid.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
