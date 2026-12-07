#!/usr/bin/env python3
"""mk_i4pack_case.py — dump a real H3 int8 tensor slice for the C packer equality test.

Writes build/i4pack_case.bin = hdr {N,K,G} u32 | int8 W[N,K] | f32 S[N].
Then tools/bench_i4pack.exe packs it, and this script can compare bytes:
    python tools/mk_i4pack_case.py --compare
"""
import argparse
import importlib.util
import os
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CASE = os.path.join(ROOT, "build", "i4pack_case.bin")
COUT = os.path.join(ROOT, "build", "i4pack_c.bin")
SRC = "C:/HOT/models/h3/minimax_h3_pi2step_i8.safetensors"
TENSOR = "blocks.0.mlp.fc1.weight"


def load_packer():
    spec = importlib.util.spec_from_file_location("pk", os.path.join(HERE, "pack_i4.py"))
    pk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pk)
    return pk


def make(rows: int, group: int) -> None:
    pk = load_packer()
    hdr, ds = pk.read_header(SRC)
    os.makedirs(os.path.dirname(CASE), exist_ok=True)
    with open(SRC, "rb") as f:
        W = pk.read_tensor(f, ds, hdr, TENSOR)
        S = pk.read_tensor(f, ds, hdr, TENSOR + "_scale").reshape(-1).astype(np.float32)
    W = np.ascontiguousarray(W[:rows, :])
    S = np.ascontiguousarray(S[:rows])
    with open(CASE, "wb") as f:
        f.write(struct.pack("<3I", W.shape[0], W.shape[1], group))
        f.write(W.tobytes())
        f.write(S.tobytes())
    print(f"case: {TENSOR} [{W.shape[0]},{W.shape[1]}] G={group} -> {CASE} "
          f"({os.path.getsize(CASE)} bytes)")


def compare() -> int:
    pk = load_packer()
    with open(CASE, "rb") as f:
        N, K, G = struct.unpack("<3I", f.read(12))
        W = np.frombuffer(f.read(N * K), dtype=np.int8).reshape(N, K)
        S = np.frombuffer(f.read(4 * N), dtype=np.float32)
    ref_packed, ref_scale = pk.quant_rows(W, S, G)
    with open(COUT, "rb") as f:
        cN, cK, cNG = struct.unpack("<3I", f.read(12))
        c_packed = np.frombuffer(f.read(cN * (cK // 2)), dtype=np.uint8).reshape(cN, cK // 2)
        c_scale = np.frombuffer(f.read(4 * cN * cNG), dtype=np.float32).reshape(cN, cNG)
    ok = True
    if (cN, cK, cNG) != (N, K, K // G if G else 1):
        print(f"FAIL header: C {(cN, cK, cNG)} vs ref {(N, K, K // G if G else 1)}")
        ok = False
    nb = int(np.count_nonzero(c_packed != ref_packed))
    ns = int(np.count_nonzero(c_scale != ref_scale))
    print(f"packed bytes: {c_packed.size}  differing={nb}")
    print(f"scale floats: {c_scale.size}  differing={ns}")
    if nb or ns:
        idx = np.argwhere(c_packed != ref_packed)[:8]
        for i, j in idx:
            print(f"  pack[{i},{j}] C=0x{c_packed[i, j]:02x} ref=0x{ref_packed[i, j]:02x}")
        sidx = np.argwhere(c_scale != ref_scale)[:8]
        for i, j in sidx:
            print(f"  scale[{i},{j}] C={c_scale[i, j]!r} ref={ref_scale[i, j]!r}")
        ok = False
    print("BYTE-EQUAL: PASS" if ok else "BYTE-EQUAL: FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=1024)
    ap.add_argument("--group", type=int, default=64)
    ap.add_argument("--compare", action="store_true")
    a = ap.parse_args()
    if a.compare:
        sys.exit(compare())
    make(a.rows, a.group)
