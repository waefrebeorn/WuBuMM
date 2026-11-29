#!/usr/bin/env python3
"""1:1 check of the engine's text conditioning path (condition_proj -> token_refiner -> post_quant?).

    /c/AI_NVMe/pi3/venv/Scripts/python.exe tools/h3_text_refiner_check.py

Compares ComfyUI's own TokenRefiner applied to build/text_embeds_raw.bin [76,5120] against the
engine's build/c_text_refined.bin [76,5376]. The DiT is conditioned on this tensor; if it is wrong
the model still emits a smooth, plausible-statistics latent that decodes to nothing - which is
exactly the symptom, and every block-level check passes because they are fed this tensor.
"""
import json
import struct
import sys

import numpy as np
import torch

sys.path.insert(0, "C:/AI_NVMe/pi3/ComfyUI_core")
CKPT = "C:/AI_NVMe/models/h3/minimax_h3_pi2step_f16.safetensors"


def main():
    from comfy.ldm.minimax.model import TokenRefiner
    import comfy.ops

    f = open(CKPT, "rb")
    n = struct.unpack("<Q", f.read(8))[0]
    hdr = json.loads(f.read(n))
    base = 8 + n

    def get(name):
        e = hdr[name]
        a, b = e["data_offsets"]
        f.seek(base + a)
        raw = f.read(b - a)
        if e["dtype"] == "BF16":
            u = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
            return torch.from_numpy(u.view(np.float32).reshape(e["shape"]).copy())
        if e["dtype"] == "F32":
            return torch.from_numpy(np.frombuffer(raw, dtype=np.float32).reshape(e["shape"]).copy())
        return torch.from_numpy(np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(e["shape"]).copy())

    ref = TokenRefiner(2, 5376, 56, 128, 14336, 1e-6, 1e-6, 1e-5, dtype=torch.float32, device="cpu",
                       operations=comfy.ops.manual_cast)
    sd = {}
    for k in hdr:
        if k.startswith("token_refiner."):
            sd[k[len("token_refiner."):]] = get(k)
    miss, unexp = ref.load_state_dict(sd, strict=False)
    print(f"  token_refiner: {len(sd)} tensors, missing {len(miss)} unexpected {len(unexp)}")

    import os
    src = os.environ.get("TEXT_RAW", "build/text_embeds_raw.bin")
    flat = np.fromfile(src, dtype=np.float32)
    raw = flat.reshape(-1, 5120)
    print(f"  raw {src}: {raw.shape[0]} tokens")
    x = torch.from_numpy(raw)
    proj = get("condition_proj.weight")
    bias = get("condition_proj.bias")
    h = x @ proj.T + bias
    with torch.no_grad():
        y = ref(h)
    print(f"  reference refined rms {y.pow(2).mean().sqrt():.4f}")

    eng = np.fromfile("build/c_text_refined.bin", dtype=np.float32)
    eng = eng.reshape(-1, 5376) if eng.size % 5376 == 0 else eng[2:].reshape(-1, 5376)
    n2 = min(eng.shape[0], y.shape[0])
    a = y[:n2].numpy().ravel().astype(np.float64)
    b = eng[:n2].ravel().astype(np.float64)
    cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    print(f"  engine refined rms {np.sqrt((b**2).mean()):.4f}  cos {cos:.9f}")
    print("RESULT:", "1:1" if cos >= 0.999999 else "MISMATCH")
    return 0 if cos >= 0.999999 else 1


if __name__ == "__main__":
    sys.exit(main())
