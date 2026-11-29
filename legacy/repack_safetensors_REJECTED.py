#!/usr/bin/env python3
"""repack_safetensors.py — rebuild a safetensors file whose data region has zero-padding holes.

Why: safetensors requires the tensor data to be one contiguous, in-order buffer. A merge
script that aligned each `*.weight_scale` tensor to a boundary wrote 12.2 MB of zero padding
into the data region and recorded the padded offsets, so every loader rejects the file with
"invalid offset for tensor X" even though every tensor's bytes are exactly where the header
says they are.

This rewrites the header with contiguous offsets and copies each tensor's declared byte
range, in declared order. Content is untouched -- holes are dropped. Verify with safe_open
afterwards and compare dtype/shape counts against the source header.

Usage: python tools/repack_safetensors.py --src big.safetensors --dst big_repacked.safetensors
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys

BUF = 64 << 20


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    a = ap.parse_args()

    src_size = os.path.getsize(a.src)
    with open(a.src, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        raw = f.read(n)
    hdr = json.loads(raw)
    meta = hdr.pop("__metadata__", None)
    base = 8 + n

    items = sorted(hdr.items(), key=lambda kv: kv[1]["data_offsets"][0])

    # sanity: no overlaps, everything inside the file
    prev_end = 0
    for k, v in items:
        s, e = v["data_offsets"]
        if s < prev_end:
            print(f"OVERLAP at {k}: {v['data_offsets']} < {prev_end}")
            return 2
        if e > src_size - base:
            print(f"OUT OF RANGE at {k}: {v['data_offsets']} > {src_size - base}")
            return 2
        prev_end = e

    new = {}
    off = 0
    for k, v in items:
        s, e = v["data_offsets"]
        size = e - s
        new[k] = {"dtype": v["dtype"], "shape": v["shape"], "data_offsets": [off, off + size]}
        off += size
    if meta is not None:
        new["__metadata__"] = meta

    js = json.dumps(new, separators=(",", ":")).encode()
    pad = (8 - (len(js) % 8)) % 8
    js += b" " * pad

    print(f"tensors {len(items)}  data {off/1e9:.2f} GB (was {(src_size-base)/1e9:.2f} GB)")
    with open(a.src, "rb") as fi, open(a.dst, "wb") as fo:
        fo.write(struct.pack("<Q", len(js)))
        fo.write(js)
        fi.seek(base)
        written = 0
        buf = memoryview(bytearray(BUF))
        for k, v in items:
            s, e = v["data_offsets"]
            left = e - s
            fi.seek(base + s)
            while left:
                chunk = fi.readinto(buf[: min(BUF, left)])
                if not chunk:
                    print(f"SHORT READ at {k}")
                    return 3
                fo.write(buf[:chunk])
                left -= chunk
                written += chunk
    print(f"wrote {a.dst}  {os.path.getsize(a.dst)/1e9:.2f} GB  tensor bytes {written/1e9:.2f} GB")

    from safetensors import safe_open
    with safe_open(a.dst, framework="np") as f:
        ks = list(f.keys())
        print(f"VERIFY: opened OK, {len(ks)} tensors; sample {ks[:3]}")
        if len(ks) != len(items):
            print("VERIFY FAIL: tensor count changed")
            return 4
        for k in ks[:2]:
            print(" ", k, f.get_slice(k).get_shape(), f.get_slice(k).get_dtype())
    print("VERIFY OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
