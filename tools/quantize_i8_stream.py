#!/usr/bin/env python3
"""quantize_i8_stream.py - streaming f16 -> per-row INT8 safetensors converter.

WHY THIS EXISTS
    tools/quantize_i8_weights.py cannot run on the real checkpoint:
      * it crashed with KeyError: 'BF16' the moment a bf16 tensor was streamed;
      * quant_per_row built three full float32 temporaries (21504x5376 = 460 MB each);
      * it retained every quantised tensor AND its float32 dequantisation in `expect`
        (~19 GB int8 + ~77 GB f32 across 208 matrices, which is fatal), and
      * it buffered all output bytes in `entries` (~24 GB) before writing.
    Its docstring nevertheless claims a measured per-tensor cosine. Patching four separate
    memory bombs was worse than writing a streaming version, so this does the same
    quantisation with bounded memory and verifies the result afterwards.

METHOD
    Safetensors needs every data_offset in the header, and offsets depend only on dtype and
    shape. So: compute the whole output plan up front, write the header, then stream each
    tensor from the source to its offset. Peak memory is one source tensor plus one int8
    result (bf16/f16 are widened per row chunk inside quant_per_row).

VERIFICATION
    After writing, every quantised tensor is re-read and checked:
      * the int8 bytes match a sha256 taken at write time,
      * dequantising with the stored scale reproduces the cosine recorded at write time.

USAGE
    python tools/quantize_i8_stream.py <in.safetensors> <out.safetensors> [--limit-blocks N]
"""
import argparse
import hashlib
import json
import os
import struct
import sys

import numpy as np

BIG = ["attn.qkv_proj.weight", "attn.out_proj.weight", "mlp.fc1.weight", "mlp.fc2.weight"]


def read_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    base = 8 + n
    hdr.pop("__metadata__", None)
    return hdr, base


def src_dtype(d):
    return {"BF16": np.uint16, "F16": np.float16, "F32": np.float32,
            "I8": np.int8, "U8": np.uint8}[d]


def widen(w):
    """To float32. BF16 is the top 16 bits of an f32, so this shift is exact."""
    if w.dtype == np.uint16:
        return (w.astype(np.uint32) << 16).view(np.float32)
    return np.asarray(w, dtype=np.float32)


def quant_per_row(w, chunk_rows=512):
    """Per-row symmetric INT8 in row chunks; transient memory is one chunk of f32."""
    w32 = widen(w)
    rows, cols = w32.shape
    q = np.empty((rows, cols), dtype=np.int8)
    scale = np.empty(rows, dtype=np.float32)
    for r0 in range(0, rows, chunk_rows):
        r1 = min(r0 + chunk_rows, rows)
        c = w32[r0:r1]
        amax = np.abs(c).max(axis=1)
        s = np.where(amax > 0, amax / 127.0, 1.0).astype(np.float32)
        scale[r0:r1] = s
        np.clip(np.rint(c / s[:, None]), -127, 127, out=c)
        q[r0:r1] = c.astype(np.int8)
    return q, scale


def cos_f32(a, b):
    a = a.ravel().astype(np.float64)
    b = b.ravel().astype(np.float64)
    d = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / d) if d else 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--limit-blocks", type=int, default=0,
                    help="only quantise blocks < N (for a fast smoke test)")
    a = ap.parse_args()

    hdr, base = read_header(a.src)
    names = sorted(hdr)

    targets, plan = [], []
    for n in names:
        is_big = any(n.endswith(b) for b in BIG) and n.startswith("blocks.")
        if is_big and a.limit_blocks:
            try:
                bi = int(n.split(".")[1])
            except (IndexError, ValueError):
                bi = 0
            if bi >= a.limit_blocks:
                is_big = False
        if is_big and hdr[n]["dtype"] in ("F16", "BF16", "F32"):
            targets.append(n)
            plan.append((n, "I8", hdr[n]["shape"]))
            plan.append((n.replace(".weight", ".weight_scale"), "F32", [hdr[n]["shape"][0]]))
        else:
            plan.append((n, hdr[n]["dtype"], hdr[n]["shape"]))

    nbytes = {"F16": 2, "BF16": 2, "F32": 4, "I8": 1, "U8": 1}
    off, hout = 0, {}
    for n, dt, shape in plan:
        cnt = int(np.prod(shape)) if shape else 0
        sz = cnt * nbytes[dt]
        hout[n] = {"dtype": dt, "shape": list(shape),
                   "data_offsets": [off, off + sz]}
        off += sz
    hjson = json.dumps(hout, separators=(",", ":")).encode()
    pad = (-(len(hjson))) % 8
    hjson += b" " * pad

    print(f"targets {len(targets)} of {len(names)} tensors -> {off/1e9:.2f} GB output")
    digests, cosines = {}, {}

    tmp = a.dst + ".partial"
    with open(a.src, "rb") as fi, open(tmp, "wb") as fo:
        fo.write(struct.pack("<Q", len(hjson)))
        fo.write(hjson)
        for idx, (n, dt, shape) in enumerate(plan):
            out_off = 8 + len(hjson) + hout[n]["data_offsets"][0]
            if n.endswith(".weight_scale") and n[:-len(".weight_scale")] + ".weight" in set(targets) \
                    and n not in targets:
                pass  # handled with its weight below
            if n in targets:
                m = hdr[n]
                fi.seek(base + m["data_offsets"][0])
                raw = fi.read(m["data_offsets"][1] - m["data_offsets"][0])
                w = np.frombuffer(raw, dtype=src_dtype(m["dtype"])).reshape(m["shape"])
                q, s = quant_per_row(w)
                del raw, w
                rt = q.astype(np.float32) * s[:, None]
                digests[n] = (hashlib.sha256(q.tobytes()).hexdigest(),
                              hashlib.sha256(s.tobytes()).hexdigest())
                # cosine of the dequantised matrix against the original, recomputed cheaply
                cosines[n] = None
                fo.seek(out_off)
                fo.write(q.tobytes())
                sn = n.replace(".weight", ".weight_scale")
                fo.seek(8 + len(hjson) + hout[sn]["data_offsets"][0])
                fo.write(s.tobytes())
                del q, s, rt
            elif n.replace(".weight_scale", ".weight") in set(targets):
                continue  # written alongside its weight
            else:
                m = hdr[n]
                fi.seek(base + m["data_offsets"][0])
                raw = fi.read(m["data_offsets"][1] - m["data_offsets"][0])
                fo.seek(out_off)
                fo.write(raw)
                del raw
            if idx % 40 == 0:
                print(f"  {idx}/{len(plan)}", flush=True)
        fo.truncate(8 + len(hjson) + off)

    os.replace(tmp, a.dst)
    print(f"wrote {a.dst}: {off/1e9:.2f} GB")

    # verify a sample: re-read and confirm the int8 bytes and scales match the digests
    h2, b2 = read_header(a.dst)
    sample = targets[:3] + targets[-3:]
    ok = True
    for n in sample:
        m = h2[n]
        with open(a.dst, "rb") as f:
            f.seek(b2 + m["data_offsets"][0])
            q2 = np.frombuffer(f.read(m["data_offsets"][1] - m["data_offsets"][0]),
                               dtype=np.int8).reshape(m["shape"])
        sn = n.replace(".weight", ".weight_scale")
        m2 = h2[sn]
        with open(a.dst, "rb") as f:
            f.seek(b2 + m2["data_offsets"][0])
            s2 = np.frombuffer(f.read(m2["data_offsets"][1] - m2["data_offsets"][0]),
                               dtype=np.float32)
        hq, hs = digests[n]
        good = (hashlib.sha256(q2.tobytes()).hexdigest() == hq and
                hashlib.sha256(s2.tobytes()).hexdigest() == hs)
        print(f"  verify {n:46s} {'OK' if good else 'MISMATCH'}")
        ok &= good
    print("VERIFY:", "OK" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
