#!/usr/bin/env python3
"""i8_weight_error.py — measure the W8A8 weight-side error on the real checkpoint.

Reads f16 tensors straight out of the safetensors file (CPU only, mmap, no GPU), applies
the published per-channel INT8 recipe (one scale per output row, symmetric, [-127,127]),
dequantises, and reports cosine + relative RMS against the original f16 weights.

This decides half of A1 before any kernel is wired: if per-channel INT8 weights hold
cos >= 0.9999, the weight side is not the risk and only activation quantisation needs
proving. If they do not, the recipe needs the fragile-layer protection first.

Usage:
    python tools/i8_weight_error.py <model.safetensors> [--tensors N] [--blocks 0,1,25,49]
"""
import argparse
import json
import mmap
import struct
import sys

import numpy as np


def load_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    return hdr, 8 + n


DTYPE = {"F16": np.float16, "F32": np.float32, "BF16": None, "I8": np.int8}


def tensor(path, hdr, base, name):
    meta = hdr[name]
    off = base + meta["data_offsets"][0]
    end = base + meta["data_offsets"][1]
    dt = DTYPE[meta["dtype"]]
    if dt is None:
        raise ValueError(f"{name}: dtype {meta['dtype']} unsupported here")
    a = np.memmap(path, dtype=dt, mode="r", offset=off, shape=(end - off) // np.dtype(dt).itemsize)
    return a, meta["shape"]


def quantise_per_row(w, bits=8):
    """Symmetric per-output-row INT8, exactly what the kernel's per-channel scale means."""
    w32 = w.astype(np.float32)
    amax = np.abs(w32).max(axis=1, keepdims=True)
    qmax = (1 << (bits - 1)) - 1
    scale = np.where(amax > 0, amax / qmax, 1.0)
    q = np.clip(np.rint(w32 / scale), -qmax, qmax).astype(np.int8)
    return q, scale, q.astype(np.float32) * scale


def cos(a, b):
    af, bf = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
    na, nb = np.linalg.norm(af), np.linalg.norm(bf)
    return float(af @ bf / (na * nb)) if na and nb else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--blocks", default="0,25,49")
    ap.add_argument("--tensors", type=int, default=4, help="how many distinct tensor names per block")
    a = ap.parse_args()

    hdr, base = load_header(a.model)
    blocks = [int(b) for b in a.blocks.split(",")]
    layer_names = ["attn.qkv_proj.weight", "attn.out_proj.weight", "mlp.fc1.weight", "mlp.fc2.weight"]

    print(f"{'tensor':52s} {'shape':>14s} {'cos':>12s} {'rel_rms':>9s} {'maxabs':>9s}")
    print("-" * 100)
    worst = 1.0
    for b in blocks:
        for ln in layer_names[: a.tensors]:
            name = f"blocks.{b}.{ln}"
            if name not in hdr:
                alt = name.replace("mlp.fc1", "mlp.fc1").replace("mlp.fc2", "mlp.fc2")
                if alt not in hdr:
                    continue
                name = alt
            w, shape = tensor(a.model, hdr, base, name)
            if len(shape) != 2:
                continue
            w2 = np.asarray(w).reshape(shape)
            q, s, dq = quantise_per_row(w2)
            c = cos(w2, dq)
            rel = float(np.linalg.norm((w2.astype(np.float32) - dq).ravel()) /
                        max(np.linalg.norm(w2.astype(np.float32).ravel()), 1e-30))
            mx = float(np.abs(w2.astype(np.float32) - dq).max())
            worst = min(worst, c)
            print(f"{name:52s} {str(shape):>14s} {c:12.9f} {rel:9.5f} {mx:9.5f}")
            del w2, q, dq
    print("-" * 100)
    print(f"worst cosine across sampled tensors: {worst:.9f}")
    print("interpretation: per-CHANNEL int8 weights are safe if cos >= 0.9999; the risk")
    print("then sits entirely on activations, which is what quant_act_i8.comp handles.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
