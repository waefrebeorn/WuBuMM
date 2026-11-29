#!/usr/bin/env python3
"""kokoro_voice_dump.py — convert a Kokoro voice .pt into the raw C11 table.

Kokoro selects its style vector by TOKEN COUNT: `voice[len(tokens)]` out of a
[510, 1, 256] F32 tensor. Our engine must not parse torch pickles at runtime, so
this tool does the one-time conversion:

    python tools/kokoro_voice_dump.py models/kokoro/voices/af_heart.pt \
        --out build/kokoro_voice/af_heart.bin

writes `af_heart.bin` (little-endian F32, row-major [rows, dim]) plus a JSON
sidecar recording rows/dim and the sha256 of both files.

`--row N --row-out x.bin` also writes a single row exactly as the C reader must
return it, so the C test can prove byte equality (not "close enough").

Needs torch. It runs once, offline; the inference path stays pure C11.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_tensor(path: Path):
    import torch

    try:
        obj = torch.load(path, weights_only=True, map_location="cpu")
    except Exception:
        # older torch / older pickle: still our own file on disk
        obj = torch.load(path, map_location="cpu")
    if isinstance(obj, dict):
        # some Kokoro exports wrap the table
        for key in ("voice", "style", "data", "tensor"):
            if key in obj:
                obj = obj[key]
                break
        else:
            raise SystemExit(f"{path}: dict without a known voice key: {list(obj)[:6]}")
    if not hasattr(obj, "shape"):
        raise SystemExit(f"{path}: not a tensor after unwrap: {type(obj)}")
    return obj


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("voice_pt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--row", type=int, default=None, help="also export this row")
    ap.add_argument("--row-out", default=None, help="where to write the single row")
    a = ap.parse_args(argv)

    src = Path(a.voice_pt)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    t = load_tensor(src)
    if t.dim() == 3 and t.shape[1] == 1:
        t = t[:, 0, :]
    if t.dim() != 2:
        raise SystemExit(f"expected [rows,1,dim] or [rows,dim], got {tuple(t.shape)}")
    if t.dtype.__str__() != "torch.float32":
        t = t.float()
    t = t.contiguous().cpu()

    rows, dim = int(t.shape[0]), int(t.shape[1])
    raw = t.numpy().astype("<f4", copy=False).tobytes()
    out.write_bytes(raw)

    meta = {
        "source": str(src),
        "source_sha256": sha256(src),
        "rows": rows,
        "dim": dim,
        "dtype": "float32-le",
        "bytes": len(raw),
        "bin_sha256": hashlib.sha256(raw).hexdigest(),
        "index_rule": "style = table[len(phoneme_ids)]",
        "note": "row 0 is unused by Kokoro (a 0-token sequence has no style)",
    }

    if a.row is not None:
        if not (0 <= a.row < rows):
            raise SystemExit(f"--row {a.row} outside [0,{rows - 1}]")
        row_out = Path(a.row_out or out.with_suffix(f".row{a.row}.bin"))
        row_bytes = t[a.row].numpy().astype("<f4", copy=False).tobytes()
        row_out.write_bytes(row_bytes)
        meta["row_export"] = {"row": a.row, "path": str(row_out),
                              "bytes": len(row_bytes),
                              "sha256": hashlib.sha256(row_bytes).hexdigest()}
        print(f"row {a.row}: {len(row_bytes)} B -> {row_out}")

    meta_path = out.with_suffix(".json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"{src.name}: [{rows},{dim}] F32 -> {out} ({len(raw)} B)")
    print(f"sidecar: {meta_path}")
    print(f"bin sha256: {meta['bin_sha256']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
