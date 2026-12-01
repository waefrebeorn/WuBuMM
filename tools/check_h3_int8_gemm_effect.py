#!/usr/bin/env python3
"""Measure what INT8 quantisation does to the actual GEMM the engine runs.

The exporter's per-row scale = max|w|/127 is a design choice, not a free lunch. What matters is not
the weight-space error (always <= s/2) but the error in `W @ x`, because that is what the block
computes. This script loads a block's exported `.i8`/`.scale` next to the checkpoint's fp16 weights
and reports the cosine similarity and relative error of the matvec for every matrix in the block.

It measures a *lower bound on damage*: a random Gaussian x. A real activation vector can be worse
(or better) depending on its distribution, so this is the cheap sanity gate, not a substitute for an
end-to-end parity run.

usage: python3 tools/check_h3_int8_gemm_effect.py [--block N] [--trials T] [--ckpt PATH] [--dir DIR]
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
WDIR = ROOT / "build" / "h3_q8_weights"
TOL_COS = 0.999

# label -> (checkpoint tensor, row0 as a function of H/IH/FD, nrows, cols)
LAYOUT = [
    ("q",   "blocks.{b}.attn.qkv_proj.weight", lambda HI: 0,                  "IH", "H"),
    ("k",   "blocks.{b}.attn.qkv_proj.weight", lambda HI: HI[1],              "IH", "H"),
    ("v",   "blocks.{b}.attn.qkv_proj.weight", lambda HI: 2 * HI[1],          "IH", "H"),
    ("out", "blocks.{b}.attn.out_proj.weight", lambda HI: 0,                  "H",  "IH"),
    ("ffg", "blocks.{b}.mlp.fc1.weight",       lambda HI: 0,                  "FD", "H"),
    ("ff1", "blocks.{b}.mlp.fc1.weight",       lambda HI: HI[2],              "FD", "H"),
    ("ff2", "blocks.{b}.mlp.fc2.weight",       lambda HI: 0,                  "H",  "FD"),
]


def read_header(path: Path) -> tuple[dict, int]:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    return hdr, 8 + n


def read_rows(path: Path, hdr: dict, base: int, name: str, row0: int, nrows: int) -> np.ndarray:
    e = hdr[name]
    cols = e["shape"][1]
    dt = {"F16": np.float16, "F32": np.float32, "BF16": None}[e["dtype"]] if e["dtype"] != "BF16" else None
    start, _ = e["data_offsets"]
    with open(path, "rb") as f:
        f.seek(base + start + row0 * cols * 2)
        raw = f.read(nrows * cols * 2)
    if e["dtype"] == "F16":
        return np.frombuffer(raw, dtype=np.float16).reshape(nrows, cols).astype(np.float32)
    if e["dtype"] == "BF16":
        u = np.frombuffer(raw, dtype=np.uint16).reshape(nrows, cols).astype(np.uint32) << 16
        return u.view(np.float32)
    return np.frombuffer(raw, dtype=np.float32).reshape(nrows, cols)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--block", type=int, default=0)
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--ckpt", default=str(CKPT))
    ap.add_argument("--dir", default=str(WDIR))
    a = ap.parse_args()

    ckpt = Path(a.ckpt)
    wdir = Path(a.dir)
    if not ckpt.exists():
        print(f"SKIP  no checkpoint at {ckpt}")
        return 0
    hdr, base = read_header(ckpt)
    H = hdr[f"blocks.{a.block}.attn.qkv_proj.weight"]["shape"][1]
    IH = hdr[f"blocks.{a.block}.attn.qkv_proj.weight"]["shape"][0] // 3
    FD = hdr[f"blocks.{a.block}.mlp.fc1.weight"]["shape"][0] // 2
    print(f"block {a.block}: H={H} IH={IH} FD={FD}")

    rng = np.random.default_rng(1234)
    ok = True
    for label, tmpl, row0f, nrows_k, cols_k in LAYOUT:
        dims = {"H": H, "IH": IH, "FD": FD}
        nrows, cols = dims[nrows_k], dims[cols_k]
        name = tmpl.format(b=a.block)
        W = read_rows(ckpt, hdr, base, name, row0f((0, IH, FD)), nrows)
        q = np.fromfile(wdir / f"block_{a.block}_{label}.i8", dtype=np.int8,
                        count=nrows * cols).reshape(nrows, cols)
        s = np.fromfile(wdir / f"block_{a.block}_{label}.scale", dtype=np.float32, count=nrows)
        Wq = q.astype(np.float32) * s[:, None]

        worst_cos, worst_rel = 1.0, 0.0
        for _ in range(a.trials):
            x = rng.standard_normal(cols).astype(np.float32)
            y_ref = W @ x
            y_q = Wq @ x
            cos = float(np.dot(y_ref, y_q) / (np.linalg.norm(y_ref) * np.linalg.norm(y_q) + 1e-30))
            rel = float(np.linalg.norm(y_ref - y_q) / (np.linalg.norm(y_ref) + 1e-30))
            worst_cos = min(worst_cos, cos)
            worst_rel = max(worst_rel, rel)

        w_rel = float(np.abs(Wq - W).max() / (np.abs(W).max() + 1e-30))
        good = worst_cos >= TOL_COS
        ok &= good
        print(f"{'PASS' if good else 'FAIL'}  {label:4s} {nrows}x{cols}  "
              f"cos={worst_cos:.7f}  y_rel={worst_rel:.3e}  w_rel_max={w_rel:.3e}")

    print(f"\nINT8 GEMM EFFECT: {'PASS' if ok else 'FAIL'} (cos tolerance {TOL_COS})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
