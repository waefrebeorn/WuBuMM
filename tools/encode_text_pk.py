#!/usr/bin/env python3
"""encode_text_pk.py — produce MiniMax-H3 conditioning with a Plato's Key adapter.

Replaces the 26.7 GB Qwen3-VL-32B encoder with a small donor + a closed-form Ridge key,
writing the exact files the C11 engine already parses:

    build/text_embeds_raw.bin        float32 [T x 5120]
    build/text_embeds_raw_meta.txt   "shape=<T>x5120\\ndtype=float32\\n"

Math (from models/pk/tooling/platos_key_core.py, verified):
    y = (x - donor_mean) @ R * scale + target_mean
NOTE the order: scale multiplies BEFORE target_mean is added.

Usage (use the Wan2GP venv, which has torch+transformers):
  python tools/encode_text_pk.py --prompt "a steam train in the alps" \\
      --donor Qwen/Qwen3.5-0.8B \\
      --key models/pk/qwen3.5/minimax_h3_32b_pk_ridge_qwen3.5_0.8b.safetensors \\
      --compare build/text_embeds_raw_backup.bin
"""
import argparse
import json
import os
import struct
import sys

import numpy as np


def read_key(path):
    """Read a Plato's Key safetensors: R [d_donor, d_target], donor_mean, target_mean, scale."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        base = 8 + n
        meta = hdr.pop("__metadata__", {}) or {}
        out = {}
        for name in ("R", "donor_mean", "target_mean", "scale"):
            if name not in hdr:
                raise SystemExit(f"key is missing tensor '{name}' (has {list(hdr)})")
            info = hdr[name]
            off = base + info["data_offsets"][0]
            nbytes = info["data_offsets"][1] - info["data_offsets"][0]
            f.seek(off)
            buf = f.read(nbytes)
            dt = {"F32": np.float32, "F16": np.float16, "BF16": None}[info["dtype"]]
            if dt is None:
                raise SystemExit(f"{name}: BF16 keys unsupported here")
            out[name] = np.frombuffer(buf, dtype=dt).astype(np.float32).reshape(info["shape"])
    return out, meta


def apply_key(x, key):
    """x: [T, d_donor] float32 -> [T, d_target] float32, exactly as the reference does."""
    y = (x.astype(np.float32) - key["donor_mean"]) @ key["R"]
    y *= float(key["scale"][0])
    y += key["target_mean"]
    return y


def donor_hidden(prompt, donor, max_tokens):
    """Last-layer hidden state of the donor encoder, [T, d_donor] float32."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(donor, trust_remote_code=True)
    model = AutoModel.from_pretrained(donor, torch_dtype=torch.bfloat16,
                                      device_map="cpu", trust_remote_code=True)
    model.eval()
    enc = tok(prompt, return_tensors="pt", truncation=True, max_length=max_tokens)
    with torch.no_grad():
        out = model(**enc, output_hidden_states=True)
    h = out.hidden_states[-1]                      # tap_layer = -1
    return h[0].to(torch.float32).numpy(), enc["input_ids"].shape[1]


def write_engine_files(y, out_bin, out_meta):
    os.makedirs(os.path.dirname(out_bin) or ".", exist_ok=True)
    y.astype(np.float32).tofile(out_bin)
    with open(out_meta, "w", encoding="utf-8", newline="") as f:
        f.write(f"shape={y.shape[0]}x{y.shape[1]}\r\ndtype=float32\r\n")
    print(f"wrote {out_bin}  [{y.shape[0]} x {y.shape[1]}] {y.nbytes} bytes")
    print(f"wrote {out_meta}")


def cos(a, b):
    a = a.ravel().astype(np.float64)
    b = b.ravel().astype(np.float64)
    d = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / d) if d > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", required=False)
    ap.add_argument("--donor")
    ap.add_argument("--key", required=True)
    ap.add_argument("--out-bin", default="build/text_embeds_raw.bin")
    ap.add_argument("--out-meta", default="build/text_embeds_raw_meta.txt")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--compare", help="reference .bin (e.g. the native 32B dump) to score against")
    ap.add_argument("--selftest", action="store_true", help="math check on random data, no model needed")
    a = ap.parse_args()

    key, meta = read_key(a.key)
    print(f"key: R{key['R'].shape} scale={float(key['scale'][0]):.6f} "
          f"donor={meta.get('donor_model')} target={meta.get('d_target')}")

    if a.selftest:
        rng = np.random.default_rng(0)
        x = rng.standard_normal((7, key["R"].shape[0])).astype(np.float32)
        y = apply_key(x, key)
        y2 = (x - key["donor_mean"]) @ key["R"] * float(key["scale"][0]) + key["target_mean"]
        print("selftest max|diff| vs expanded form:", float(np.abs(y - y2).max()),
              "| out shape", y.shape)
        return

    if not (a.prompt and a.donor):
        raise SystemExit("--prompt and --donor are required (or use --selftest)")
    x, ntok = donor_hidden(a.prompt, a.donor, a.max_tokens)
    print(f"donor hidden: [{x.shape[0]} x {x.shape[1]}] from {ntok} tokens")
    y = apply_key(x, key)
    write_engine_files(y, a.out_bin, a.out_meta)

    if a.compare:
        ref = np.fromfile(a.compare, dtype=np.float32)
        print(f"\nreference: {ref.size} floats ({ref.size // y.shape[1]} tokens)")
        t = min(ref.size // y.shape[1], y.shape[0])
        print(f"cos PK vs native (first {t} tokens, flattened): "
              f"{cos(y[:t], ref[:t * y.shape[1]].reshape(t, y.shape[1])):.6f}")
        print("gate: this is a lossy adapter by design (~0.91 claimed). "
              "Below ~0.75 means wrong tap layer or token alignment.")


if __name__ == "__main__":
    main()
