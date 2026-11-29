#!/usr/bin/env python3
"""Apply a Plato's Key ridge adapter: donor text-encoder hidden -> H3's 32B hidden space.

    python3 tools/pk_ridge.py <adapter.safetensors> <donor_hidden.f32> <out.f32> [--L 76] [--d 2048]

The adapter is four tensors and one affine map:

    target[L, 5120] = ((donor[L, 2048] - donor_mean) @ R + target_mean) * scale

`R` is `[d_donor, d_target]`. That is the whole thing -- the 32B Qwen3-VL encoder this replaces
never fits in 8 GB, and the published adapter reaches R^2 0.99 against it on 2.3 M samples.

Reads the savetensors header directly (no torch, no safetensors package).
"""
import json
import struct
import sys

import numpy as np


def load_safetensors(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        base = 8 + n
        out = {}
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            dt = {b"F32": "<f4", b"F16": "<f2", b"BF16": None}.get(v["dtype"].encode())
            a, b = v["data_offsets"]
            f.seek(base + a)
            raw = f.read(b - a)
            if dt is None:  # bf16
                u = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
                out[k] = u.view(np.float32).reshape(v["shape"])
            else:
                out[k] = np.frombuffer(raw, dtype=dt).astype(np.float32).reshape(v["shape"])
        return out, hdr.get("__metadata__", {})


def main(argv):
    if len(argv) < 4:
        print(__doc__)
        return 2
    ck = load_safetensors(argv[1])
    tens = {k: v for k, v in ck[0].items()}
    R = tens["R"]
    dmean = tens["donor_mean"]
    tmean = tens["target_mean"]
    scale = float(tens["scale"].reshape(-1)[0])
    print(f"  adapter: R {R.shape} donor {dmean.shape} target {tmean.shape} scale {scale}")

    h = np.fromfile(argv[2], dtype=np.float32)
    d = R.shape[0]
    if "--d" in argv:
        d = int(argv[argv.index("--d") + 1])
    L = h.size // d
    h = h[: L * d].reshape(L, d)
    print(f"  donor hidden: [{L}, {d}] rms {np.sqrt((h ** 2).mean()):.4f}")

    y = ((h - dmean) @ R + tmean) * scale
    y.astype(np.float32).tofile(argv[3])
    print(f"  wrote {argv[3]}  [{y.shape[0]}, {y.shape[1]}] "
          f"mean {y.mean():+.4f} std {y.std():.4f} rms {np.sqrt((y**2).mean()):.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
