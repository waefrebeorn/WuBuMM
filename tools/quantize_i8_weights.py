#!/usr/bin/env python3
"""quantize_i8_weights.py — convert the f16 checkpoint's big linears to per-channel INT8.

WHY: the checkpoint we run (`*_pi2step_f16`) contains **0 I8 tensors** (1082 tensors, all
F16/BF16/F32) even though 350 leftover `weight_scale` tensors exist. So the engine's
GPU-dequant path has nothing to dequantise and we upload f16 -- ~404 MB per block, of which
the link alone is 66 ms and the staging copy another 75 ms.

Weights at per-channel INT8 were measured against this exact checkpoint
(tools/i8_weight_error.py) at cos 0.99988-0.99995 per tensor, worst 0.999674 on
blocks.49.mlp.fc2 -- inside the 0.999 gate. Halving the weight bytes therefore buys
~70 ms/block (~3.5 s/run) with error that is already characterised.

Read this as W8A16, NOT W8A8: weights become int8, activations stay f16 and are
dequantised on the GPU as today. That matters because tools/i8_alpha_sweep.py showed
INT8 *activations* cannot reach cos 0.999 even with the best SmoothQuant alpha
(best 0.99821 at alpha=0.6). The bytes win lives on the weight side; the accuracy risk
lives on the activation side. Take the win, skip the risk.

Usage:
    python tools/quantize_i8_weights.py <in.safetensors> <out.safetensors> [--dry-run] [--blocks 0,25]
"""
import argparse
import json
import struct
import sys

import numpy as np

BIG = ["attn.qkv_proj.weight", "attn.out_proj.weight", "mlp.fc1.weight", "mlp.fc2.weight"]


def read_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


def quant_per_row(w):
    w32 = w.astype(np.float32)
    amax = np.abs(w32).max(axis=1, keepdims=True)
    scale = np.where(amax > 0, amax / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.rint(w32 / scale), -127, 127).astype(np.int8)
    return q, scale.reshape(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--dry-run", action="store_true", help="quantise and report, write nothing")
    ap.add_argument("--blocks", default=None, help="comma list; default all")
    a = ap.parse_args()

    hdr, base = read_header(a.src)
    names = [k for k in hdr if k != "__metadata__"]
    want = set(int(b) for b in a.blocks.split(",")) if a.blocks else None

    targets = []
    for n in names:
        for suffix in BIG:
            if n.endswith(suffix):
                b = int(n.split(".")[1]) if n.startswith("blocks.") else -1
                if want is None or b in want:
                    targets.append(n)
                break
    print(f"targets: {len(targets)} tensors (from {len(names)} in the file)")
    if not targets:
        print("nothing matched — check the tensor naming")
        return 1

    total_in = total_out = 0
    with open(a.src, "rb") as f:
        for n in targets[: (4 if a.dry_run and not a.blocks else len(targets))]:
            m = hdr[n]
            off = base + m["data_offsets"][0]
            sz = m["data_offsets"][1] - m["data_offsets"][0]
            f.seek(off)
            raw = f.read(sz)
            dt = {"F16": np.float16, "BF16": None, "F32": np.float32}[m["dtype"]]
            if dt is None:
                print(f"skip {n}: BF16 needs conversion first")
                continue
            w = np.frombuffer(raw, dtype=dt).reshape(m["shape"])
            q, s = quant_per_row(w)
            total_in += sz
            total_out += q.nbytes + s.nbytes
            print(f"{n:48s} {str(m['shape']):>14s} -> int8 {q.nbytes/1048576:7.1f} MB "
                  f"+ scales {s.nbytes/1024:6.1f} KB")
    print(f"\nweight bytes: {total_in/1048576:.0f} MB -> {total_out/1048576:.0f} MB "
          f"({100.0*total_out/max(total_in,1):.1f}%)")
    if a.dry_run:
        print("dry run: nothing written")
        return 0
    print("full write path not enabled yet: it needs the writer validated on one block first")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
