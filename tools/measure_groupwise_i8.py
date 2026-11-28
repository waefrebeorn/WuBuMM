#!/usr/bin/env python3
"""Measure group-wise int8 quantisation quality on the REAL checkpoint, CPU only.

Per-row int8 was rejected end to end (cos 0.561): ~1.2% relative L2 error per matrix compounds
across 50 residual blocks. The question this answers, before any converter or loader work:
how much of that error does a group-wise scale actually remove, at 128/256/512 elements?

Reports cos and relative L2 error per matrix, plus the error ratio against per-row, so the
result can be compared directly with the 0.99993 figure that produced the 0.561 failure.
"""
import json
import sys

import numpy as np

CKPT = sys.argv[1] if len(sys.argv) > 1 else r"C:/AI_NVMe/models/h3/minimax_h3_pi2step_f16.safetensors"
TENSORS = [
    "blocks.0.attn.qkv_proj.weight",
    "blocks.0.attn.out_proj.weight",
    "blocks.0.mlp.fc1.weight",
    "blocks.0.mlp.fc2.weight",
    "blocks.49.mlp.fc2.weight",
]
GROUPS = [0, 128, 256, 512]  # 0 = per-row


def header(path):
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        hdr = json.loads(f.read(n).decode("utf-8"))
    base = 8 + n
    out = {}
    for k, m in hdr.items():
        if k == "__metadata__":
            continue
        s, e = m["data_offsets"]
        out[k] = (base + s, e - s, m["dtype"], m["shape"])
    return out


def load(path, ent):
    off, nbytes, dtype, shape = ent
    dt = np.float16 if dtype == "F16" else np.dtype(dtype)
    with open(path, "rb") as f:
        f.seek(off)
        raw = f.read(nbytes)
    return np.frombuffer(raw, dtype=dt).reshape(shape).astype(np.float32)


def quant_groupwise(w, group):
    """Symmetric int8 with one scale per `group` elements along the row."""
    if group == 0 or group >= w.shape[1]:
        amax = np.abs(w).max(axis=1, keepdims=True)
        q = np.clip(np.rint(w / np.maximum(amax / 127.0, 1e-12)), -127, 127)
        return q * (amax / 127.0)
    rows, cols = w.shape
    if cols % group:
        return None
    wg = w.reshape(rows, cols // group, group)
    amax = np.abs(wg).max(axis=2, keepdims=True)
    scale = np.maximum(amax / 127.0, 1e-12)
    q = np.clip(np.rint(wg / scale), -127, 127)
    return (q * scale).reshape(rows, cols)


def main():
    ent = header(CKPT)
    print(f"{'tensor':34s} {'group':>6s} {'cos':>13s} {'relL2':>11s} {'vs per-row':>11s}")
    for name in TENSORS:
        if name not in ent:
            print(f"{name:34s}  MISSING")
            continue
        w = load(CKPT, ent[name])
        row = None
        for g in GROUPS:
            d = quant_groupwise(w, g)
            if d is None:
                continue
            num = float((w * d).sum())
            den = float(np.sqrt((w * w).sum()) * np.sqrt((d * d).sum()))
            cos = num / den
            rel = float(np.linalg.norm(w - d) / np.linalg.norm(w))
            if g == 0:
                row = rel
                ratio = "1.00x"
            else:
                ratio = f"{row / rel:.2f}x"
            tag = "per-row" if g == 0 else str(g)
            print(f"{name:34s} {tag:>6s} {cos:13.9f} {rel:11.6f} {ratio:>11s}")
        del w
    print("\nper-row 0.99993 per matrix produced end-to-end cos 0.561 (L143).")
    print("A group size is only worth building if it cuts relL2 by >=3x.")


if __name__ == "__main__":
    main()
