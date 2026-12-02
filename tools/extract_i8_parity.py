#!/usr/bin/env python3
"""Extract an INT8 tensor + its per-row scale from an H3 safetensors checkpoint.

The `safetensors` package rejects this checkpoint (its .weight_scale entries carry
non-standard offsets), so the header is parsed directly: 8-byte LE header length,
then that many bytes of JSON describing name -> {dtype, shape, data_offsets}.
Data begins at 8 + header_len.

usage: extract_i8_parity.py <ckpt.safetensors> <tensor_name> <rows> <k> <out_i8> <out_scale>
"""
import json
import struct
import sys


def main() -> int:
    if len(sys.argv) != 7:
        print(__doc__)
        return 2
    ckpt, name, rows_s, k_s, out_i8, out_scale = sys.argv[1:]
    rows, k = int(rows_s), int(k_s)

    with open(ckpt, "rb") as f:
        (hlen,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(hlen).decode("utf-8"))
        data_start = 8 + hlen

        if name not in header:
            cands = [n for n in header if name in n][:8]
            print(f"tensor {name!r} not found; near matches: {cands}")
            return 3

        meta = header[name]
        sha, ske = meta["data_offsets"]
        f.seek(data_start + sha)
        raw = f.read(ske - sha)

        scale_name = name + ".weight_scale"
        if scale_name not in header:
            cands = [n for n in header if "scale" in n and n.startswith(name.rsplit(".", 1)[0])][:6]
            print(f"{scale_name!r} not found; scale candidates: {cands}")
            return 3
        smeta = header[scale_name]
        ssha, sske = smeta["data_offsets"]
        f.seek(data_start + ssha)
        sraw = f.read(sske - ssha)

    print(f"{name}: dtype={meta['dtype']} shape={meta['shape']} bytes={len(raw)}")
    print(f"{scale_name}: dtype={smeta['dtype']} shape={smeta['shape']} bytes={len(sraw)}")

    want = rows * k
    if len(raw) < want:
        print(f"FAIL tensor holds {len(raw)} B, need rows*k = {want} B")
        return 4
    if len(sraw) < rows * 4:
        print(f"FAIL scale holds {len(sraw)} B, need rows*4 = {rows * 4} B")
        return 4

    with open(out_i8, "wb") as f:
        f.write(raw[:want])
    with open(out_scale, "wb") as f:
        f.write(sraw[:rows * 4])
    print(f"wrote {out_i8} ({want} B) and {out_scale} ({rows * 4} B)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
