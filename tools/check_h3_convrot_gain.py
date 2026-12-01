#!/usr/bin/env python3
"""Does ConvRot (Hadamard rotation, group 256) beat plain row-wise INT8 on H3's real weights?

ComfyUI's int8 H3 weights are stored as `int8_tensorwise` + `convrot`, and comfy_kitchen's
`quantize_int8_convrot_weight` is:

    W_rot = W.reshape(out, K/256, 256) @ H^T   (H = normalised *regular* Hadamard, kron of H4)
    q, s  = row-wise INT8 of W_rot,  s = max|row| / 127

and, at runtime, the activation is rotated the same way:  x_rot = x.reshape(K/256, 256) @ H.
Since H is orthonormal and symmetric, dot(q, x_rot) * s == dot(W_rot, x) * s up to the *quantiser's*
own error — and the rotation spreads outliers across 256 lanes, so that error is much smaller.

This measures exactly that on block 0 of the local f16 checkpoint: same random activation, same
row-wise max/127 quantiser, plain vs convrot. It is the only honest way to decide whether to change
the exporter.

usage: python3 tools/check_h3_convrot_gain.py [--block 0] [--trials 3] [--ckpt PATH]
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
H = IH = FD = 0  # filled from the checkpoint


def regular_hadamard(size: int) -> np.ndarray:
    """comfy_kitchen.tensor.int8_utils._build_hadamard: kron of the *regular* H4, normalised."""
    h4 = np.array([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]], dtype=np.float32)
    h = h4
    while h.shape[0] < size:
        h = np.kron(h, h4).astype(np.float32)
    if h.shape[0] != size:
        raise SystemExit(f"size {size} is not a power of 4")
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


def quant_rowwise(W: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    s = np.maximum(np.abs(W).max(axis=1) / np.float32(127.0), np.float32(1e-12)).astype(np.float32)
    q = np.clip(np.rint(W / s[:, None]), -127, 127).astype(np.int8)
    return q, s


def cos_rel(y: np.ndarray, yq: np.ndarray) -> tuple[float, float]:
    ny, nq = np.linalg.norm(y), np.linalg.norm(yq)
    return float(np.dot(y, yq) / (ny * nq + 1e-30)), float(np.linalg.norm(y - yq) / (ny + 1e-30))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--block", type=int, default=0)
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--ckpt", default=str(CKPT))
    a = ap.parse_args()

    ckpt = Path(a.ckpt)
    if not ckpt.exists():
        print(f"SKIP  no checkpoint at {ckpt}")
        return 0
    hdr, base = read_header(ckpt)
    b = a.block
    qkv = hdr[f"blocks.{b}.attn.qkv_proj.weight"]["shape"]
    fc1 = hdr[f"blocks.{b}.mlp.fc1.weight"]["shape"]
    hidden, inner, ffn = qkv[1], qkv[0] // 3, fc1[0] // 2
    print(f"block {b}: H={hidden} IH={inner} FD={ffn}")

    HM = regular_hadamard(256)
    orth = float(np.abs(HM @ HM.T - np.eye(256, dtype=np.float32)).max())
    print(f"H256: orthonormal_err={orth:.3e} symmetric={np.array_equal(HM, HM.T)}")

    mats = [
        ("q",   "blocks.{b}.attn.qkv_proj.weight", 0,            inner, hidden),
        ("k",   "blocks.{b}.attn.qkv_proj.weight", inner,        inner, hidden),
        ("v",   "blocks.{b}.attn.qkv_proj.weight", 2 * inner,    inner, hidden),
        ("out", "blocks.{b}.attn.out_proj.weight", 0,            hidden, inner),
        ("ffg", "blocks.{b}.mlp.fc1.weight",       0,            ffn, hidden),
        ("ff1", "blocks.{b}.mlp.fc1.weight",       ffn,          ffn, hidden),
        ("ff2", "blocks.{b}.mlp.fc2.weight",       0,            hidden, ffn),
    ]
    for m in mats:
        if m[4] % 256:
            print(f"  {m[0]}: K={m[4]} not divisible by 256 — convrot inapplicable")
            return 2

    rng = np.random.default_rng(11)
    print(f"{'mat':4s} {'shape':>13s} {'plain cos':>10s} {'rot cos':>10s} {'plain rel':>10s} {'rot rel':>10s} {'gain':>7s}")
    worst_plain, worst_rot = 1.0, 1.0
    for label, tmpl, row0, nrows, cols in mats:
        name = tmpl.format(b=b)
        W = read_rows(ckpt, hdr, base, name, row0, nrows)
        groups = cols // 256
        Wr = (W.reshape(nrows, groups, 256) @ HM.T).reshape(nrows, cols)

        cps, crs, wcs = [], [], []
        for _ in range(a.trials):
            x = rng.standard_normal(cols).astype(np.float32)
            y = W @ x

            q, s = quant_rowwise(W)
            c0, r0 = cos_rel(y, (q.astype(np.float32) @ x) * s)

            qr, sr = quant_rowwise(Wr)
            xr = (x.reshape(groups, 256) @ HM).reshape(cols)
            c1, r1 = cos_rel(y, (qr.astype(np.float32) @ xr) * sr)

            cps.append(c0); crs.append(c1); wcs.append((r0, r1))

        wc0, wc1 = min(cps), min(crs)
        wr0 = max(w[0] for w in wcs); wr1 = max(w[1] for w in wcs)
        worst_plain = min(worst_plain, wc0); worst_rot = min(worst_rot, wc1)
        print(f"{label:4s} {f'{nrows}x{cols}':>13s} {wc0:10.7f} {wc1:10.7f} {wr0:10.3e} {wr1:10.3e} "
              f"{'x%.1f' % (wr0 / max(wr1, 1e-30)):>7s}")

    print(f"\nworst-case cos: plain {worst_plain:.7f}  convrot {worst_rot:.7f}")
    verdict = worst_rot > worst_plain
    print(f"CONVROT GAIN: {'PASS' if verdict else 'NO GAIN'}")
    return 0 if verdict else 1


if __name__ == "__main__":
    sys.exit(main())
