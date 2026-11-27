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
import hashlib
import json
import struct
import sys

import numpy as np

BIG = ["attn.qkv_proj.weight", "attn.out_proj.weight", "mlp.fc1.weight", "mlp.fc2.weight"]


def read_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n



def _numpy_dtype(d):
    """Map a safetensors dtype to numpy. BF16 has no numpy type: read it as uint16 and widen."""
    if d == "BF16":
        return np.uint16
    return {"F16": np.float16, "F32": np.float32, "I8": np.int8, "U8": np.uint8}[d]


def _to_f32(w):
    """Widen to float32 so quant_per_row always sees f32.

    BF16 is the top 16 bits of an f32, so the widening is an exact left shift - no rounding.
    This bug used to abort the whole conversion with KeyError: 'BF16' as soon as a bf16 tensor
    was streamed, which made the tool unusable on this checkpoint despite its own docstring
    claiming the program was run and measured.
    """
    if w.dtype == np.uint16:
        return (w.astype(np.uint32) << 16).view(np.float32)
    return w.astype(np.float32)


def quant_per_row(w, chunk_rows=512):
    """Per-row symmetric INT8 quantisation, processed in row chunks.

    The original built w32, |w32| and w32/scale as three full float32 temporaries. For the
    21504 x 5376 qkv matrices that is ~460 MB each and three of them at once, which raised
    numpy._core._exceptions._ArrayMemoryError on this machine. Chunking bounds the transient
    to chunk_rows * cols * 4 bytes (~11 MB) and leaves only the int8 result allocated.
    """
    w32 = np.asarray(w, dtype=np.float32)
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



def write_safetensors(path, entries):
    """entries: list of (name, dtype_str, shape, bytes) written in the given order.

    Safetensors layout: [u64 LE header_len][JSON header][data]. Every data_offset is
    relative to the start of the data section, and the header must be 8-byte padded with
    spaces. Offsets must tile the data section in order, which this writer guarantees.
    """
    header = {}
    off = 0
    blobs = []
    for name, dtype, shape, raw in entries:
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [off, off + len(raw)]}
        blobs.append(raw)
        off += len(raw)
    js = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(js)) % 8
    js += b" " * pad
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(js)))
        f.write(js)
        for b in blobs:
            f.write(b)
    return off


def verify_file(path, expect):
    """Re-read the written file and check int8 values, scales and dequant all match the digests."""
    hdr, base = read_header(path)
    ok = True
    for name, (shape, dq_h, ds_h, drt_h) in expect.items():
        m = hdr[name]
        with open(path, "rb") as f:
            f.seek(base + m["data_offsets"][0])
            q2 = np.frombuffer(f.read(m["data_offsets"][1] - m["data_offsets"][0]),
                               dtype=np.int8).reshape(shape)
        sn = name.replace(".weight", ".weight_scale")
        m2 = hdr[sn]
        with open(path, "rb") as f:
            f.seek(base + m2["data_offsets"][0])
            s2 = np.frombuffer(f.read(m2["data_offsets"][1] - m2["data_offsets"][0]),
                               dtype=np.float32)
        rt = q2.astype(np.float32) * s2[:, None]
        same_q = hashlib.sha256(q2.tobytes()).hexdigest() == dq_h
        same_s = hashlib.sha256(s2.tobytes()).hexdigest() == ds_h
        same_rt = hashlib.sha256(rt.tobytes()).hexdigest() == drt_h
        print(f"  verify {name:44s} q={'same' if same_q else 'DIFF'} "
              f"scale={'same' if same_s else 'DIFF'} dequant={'same' if same_rt else 'DIFF'}")
        ok &= same_q and same_s and same_rt
        del q2, s2, rt
    return ok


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

    # Real write: quantise, emit a valid safetensors, then re-read and verify byte-exactly.
    expect = {}
    entries = []
    written = 0
    with open(a.src, "rb") as f:
        for n in targets:
            m = hdr[n]
            f.seek(base + m["data_offsets"][0])
            raw = f.read(m["data_offsets"][1] - m["data_offsets"][0])
            dt = _numpy_dtype(m["dtype"])
            w = np.frombuffer(raw, dtype=dt).reshape(m["shape"])
            w = _to_f32(w)
            q, s = quant_per_row(w)
            del w
            # Do NOT retain (q, s, dq) per tensor: across 208 matrices the dequantised f32 copies
            # alone are ~77 GB and the int8 copies another ~19 GB, which is what exhausted memory.
            # Keep a digest instead and re-derive everything from the written file.
            rt = q.astype(np.float32) * s[:, None]
            expect[n] = (q.shape, hashlib.sha256(q.tobytes()).hexdigest(),
                         hashlib.sha256(s.tobytes()).hexdigest(),
                         hashlib.sha256(rt.tobytes()).hexdigest())
            del rt
            entries.append((n, "I8", m["shape"], q.tobytes()))
            entries.append((n.replace(".weight", ".weight_scale"), "F32", list(s.shape), s.tobytes()))
            written += 1
    total = write_safetensors(a.dst, entries)
    print(f"\nwrote {a.dst}: {written} tensors quantised, {total/1048576:.1f} MB of data")
    if verify_file(a.dst, expect):
        print("VERIFY: byte-exact round trip (int8 values, scales, and dequant) — OK")
        return 0
    print("VERIFY: FAILED")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
