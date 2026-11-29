#!/usr/bin/env python3
"""strip_comfy_quant.py -- make a ComfyUI-loadable copy of a repacked H3 safetensors file.

The `minimax_h3_pi2step_*` repacks carry 200 `*.comfy_quant` tensors of dtype U8 and shape [72]
whose bytes are **raw float32 scales**, not the JSON text ComfyUI expects. `comfy/ops.py:1375`
does `json.loads(layer_conf.numpy().tobytes())` on them and dies with
`UnicodeDecodeError: 'utf-8' codec can't decode byte 0xbc in position 1`, so the reference
implementation cannot load these files at all -- while our own engine ignores the tensors and
runs them fine.

The weights themselves are plain F16/BF16/F32, so dropping the comfy_quant tensors yields an
ordinary half-precision checkpoint. Nothing is modified in place: the source file is opened
read-only and the output is a new path.

    python tools/strip_comfy_quant.py SRC DST
"""
import json
import os
import struct
import sys

CHUNK = 64 << 20


def main():
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    src, dst = sys.argv[1], sys.argv[2]
    fin = open(src, "rb")
    n = struct.unpack("<Q", fin.read(8))[0]
    hdr = json.loads(fin.read(n))
    data_start = 8 + n
    meta = hdr.pop("__metadata__", None)

    keep = {k: v for k, v in hdr.items() if not k.endswith("comfy_quant")}
    dropped = len(hdr) - len(keep)
    print(f"  {len(hdr)} tensors, dropping {dropped} comfy_quant, keeping {len(keep)}")

    new_hdr = {}
    off = 0
    for k in sorted(keep, key=lambda x: hdr[x]["data_offsets"][0]):
        e = keep[k]
        start, end = e["data_offsets"]
        size = end - start
        new_hdr[k] = {"dtype": e["dtype"], "shape": e["shape"], "data_offsets": [off, off + size]}
        off += size
    if meta:
        new_hdr["__metadata__"] = meta
    blob = json.dumps(new_hdr, separators=(",", ":")).encode("utf-8")
    blob += b" " * ((8 - len(blob) % 8) % 8)

    total = off
    free = 0
    try:
        import shutil
        free = shutil.disk_usage(os.path.dirname(os.path.abspath(dst))).free
    except Exception:
        pass
    if free and free < total + (1 << 30):
        print(f"  REFUSING: needs {total/1e9:.1f} GB, only {free/1e9:.1f} GB free on the target")
        return 1

    fout = open(dst, "wb")
    fout.write(struct.pack("<Q", len(blob)))
    fout.write(blob)
    done = 0
    for k in sorted(keep, key=lambda x: hdr[x]["data_offsets"][0]):
        start, end = hdr[k]["data_offsets"]
        fin.seek(data_start + start)
        left = end - start
        while left:
            buf = fin.read(min(CHUNK, left))
            if not buf:
                print(f"  TRUNCATED at {k}")
                return 1
            fout.write(buf)
            left -= len(buf)
            done += len(buf)
        if done % (4 << 30) < CHUNK:
            print(f"  {done/1e9:.1f} / {total/1e9:.1f} GB")
    fout.close()
    fin.close()
    print(f"  wrote {dst} ({os.path.getsize(dst)/1e9:.2f} GB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
