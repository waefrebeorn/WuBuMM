#!/usr/bin/env python3
"""Verify the exported INT8 weights by rotating them back to the checkpoint's own basis.

Two directories are compared against the same fp16 truth:

  build/_q8_plain1   row-wise max/127, no rotation
  build/_q8_convrot  ConvRot: rows rotated by the normalised regular Hadamard (group 256), then
                     row-wise max/127

For the convrot set the check un-rotates the dequantised rows (`W_est = dequant @ H`, H is its own
inverse) and then measures the relative RMS error against the fp16 tensor. That is the only check
that can catch a *wrong* H: a self-consistent-but-wrong rotation round-trips through the same wrong
matrix and would look perfect in a rotation-agnostic test.

usage: python3 tools/check_h3_convrot_weights.py [--block 0] [--ckpt PATH]
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CKPT = Path("D:/models/h3/minimax_h3_pi4step_f16.safetensors")
PLAIN = ROOT / "build" / "_q8_plain1"
CONVROT = ROOT / "build" / "_q8_convrot"


def regular_hadamard(size: int) -> np.ndarray:
    h4 = np.array([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]], dtype=np.float32)
    h = h4
    while h.shape[0] < size:
        h = np.kron(h, h4).astype(np.float32)
    return (h / np.float32(np.sqrt(size))).astype(np.float32)


def read_header(path: Path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    return hdr, 8 + n


def read_rows(path: Path, hdr: dict, base: int, name: str, row0: int, nrows: int) -> np.ndarray:
    e = hdr[name]
    cols = e["shape"][1]
    with open(path, "rb") as f:
        f.seek(base + e["data_offsets"][0] + row0 * cols * 2)
        raw = f.read(nrows * cols * 2)
    if e["dtype"] == "F16":
        return np.frombuffer(raw, dtype=np.float16).reshape(nrows, cols).astype(np.float32)
    if e["dtype"] == "BF16":
        u = np.frombuffer(raw, dtype=np.uint16).reshape(nrows, cols).astype(np.uint32) << 16
        return u.view(np.float32)
    return np.frombuffer(raw, dtype=np.float32).reshape(nrows, cols)


def load_export(d: Path, label: str, block: int, nrows: int, cols: int):
    q = np.fromfile(d / f"block_{block}_{label}.i8", dtype=np.int8, count=nrows * cols).reshape(nrows, cols)
    s = np.fromfile(d / f"block_{block}_{label}.scale", dtype=np.float32, count=nrows)
    return q.astype(np.float32) * s[:, None], s


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--block", type=int, default=0)
    ap.add_argument("--ckpt", default=str(CKPT))
    a = ap.parse_args()
    ckpt = Path(a.ckpt)
    if not ckpt.exists():
        print(f"SKIP no checkpoint at {ckpt}")
        return 0
    for d in (PLAIN, CONVROT):
        if not (d / f"block_{a.block}_q.i8").exists():
            print(f"SKIP {d} has no block {a.block} — run the exporter first")
            return 0

    hdr, base = read_header(ckpt)
    b = a.block
    qkv = hdr[f"blocks.{b}.attn.qkv_proj.weight"]["shape"]
    fc1 = hdr[f"blocks.{b}.mlp.fc1.weight"]["shape"]
    hidden, inner, ffn = qkv[1], qkv[0] // 3, fc1[0] // 2
    HM = regular_hadamard(256)
    print(f"block {b}: H={hidden} IH={inner} FD={ffn}")

    mats = [
        ("q",   "blocks.{b}.attn.qkv_proj.weight", 0,         inner, hidden),
        ("k",   "blocks.{b}.attn.qkv_proj.weight", inner,     inner, hidden),
        ("v",   "blocks.{b}.attn.qkv_proj.weight", 2 * inner, inner, hidden),
        ("out", "blocks.{b}.attn.out_proj.weight", 0,         hidden, inner),
        ("ffg", "blocks.{b}.mlp.fc1.weight",       0,         ffn, hidden),
        ("ff1", "blocks.{b}.mlp.fc1.weight",       ffn,       ffn, hidden),
        ("ff2", "blocks.{b}.mlp.fc2.weight",       0,         hidden, ffn),
    ]

    print(f"{'mat':4s} {'shape':>13s} {'plain rel_rms':>14s} {'convrot rel_rms':>16s} {'gain':>8s}")
    worst_plain, worst_rot = 0.0, 0.0
    ok = True
    for label, tmpl, row0, nrows, cols in mats:
        name = tmpl.format(b=b)
        W = read_rows(ckpt, hdr, base, name, row0, nrows)

        Wp, _ = load_export(PLAIN, label, b, nrows, cols)
        ep = float(np.sqrt(((Wp - W) ** 2).sum() / (W ** 2).sum()))

        Wr, _ = load_export(CONVROT, label, b, nrows, cols)
        # un-rotate: rows were stored as (W @ H^T) == (W @ H) since H is symmetric
        Wc = (Wr.reshape(nrows, cols // 256, 256) @ HM.T).reshape(nrows, cols)
        ec = float(np.sqrt(((Wc - W) ** 2).sum() / (W ** 2).sum()))

        worst_plain = max(worst_plain, ep)
        worst_rot = max(worst_rot, ec)
        ok &= ec < ep
        print(f"{label:4s} {f'{nrows}x{cols}':>13s} {ep:14.3e} {ec:16.3e} {'x%.1f' % (ep / max(ec, 1e-30)):>8s}")

    print(f"\nworst rel_rms: plain {worst_plain:.3e}  convrot {worst_rot:.3e}")
    print(f"CONVROT WEIGHTS: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
