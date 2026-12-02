#!/usr/bin/env python3
"""W3A8 / W5A8 parity vectors from a REAL H3 weight, quantised by comfy-kitchen 0.2.42.

Synthetic code patterns prove the bit planes; this proves it on production data: it reads
`blocks.0.attn.out_proj.weight` (f16, 5376x7168) out of the shipped H3 checkpoint, keeps the first
128 rows, quantises at 3 and 5 bits with the same library ComfyUI v0.47.0 uses, and writes the
library's own dequantisation as the reference.

    python tools/gen_w35_real.py            -> build/w35_real_b3.bin, build/w35_real_b5.bin
"""
import importlib.util
import json
import struct
import sys
import types

import numpy as np
import torch

BASE = "C:/Users/eman5/WuBuMM/.ck042/comfy_kitchen"
OUT = "C:/Users/eman5/WuBuMM/build"
CKPT = "C:/AI_NVMe/models/h3/minimax_h3_pi2step_f16.safetensors"
TENSOR = "blocks.0.attn.out_proj.weight"
ROWS = 128


def _pkg(name, path=None):
    m = types.ModuleType(name)
    m.__path__ = [path] if path else []
    sys.modules[name] = m
    return m


def _load(modname, file):
    spec = importlib.util.spec_from_file_location(modname, file)
    m = importlib.util.module_from_spec(spec)
    sys.modules[modname] = m
    spec.loader.exec_module(m)
    return m


def load_reference():
    ck = _pkg("comfy_kitchen", BASE)
    ck.tensor = _pkg("comfy_kitchen.tensor", BASE + "/tensor")
    ck.backends = _pkg("comfy_kitchen.backends", BASE + "/backends")
    ck.backends.eager = _pkg("comfy_kitchen.backends.eager", BASE + "/backends/eager")
    packed = _load("comfy_kitchen.tensor.w4a8_packed", BASE + "/tensor/w4a8_packed.py")
    int8u = _load("comfy_kitchen.tensor.int8_utils", BASE + "/tensor/int8_utils.py")
    _load("comfy_kitchen.backends._activations", BASE + "/backends/_activations.py")
    q = types.ModuleType("comfy_kitchen.backends.eager.quantization")

    def rotate_int8_convrot_weight(weight, group_size):
        h = int8u._build_hadamard(group_size, device=weight.device, dtype=weight.dtype)
        return int8u._rotate_weight(weight, h, group_size)

    q.rotate_int8_convrot_weight = rotate_int8_convrot_weight
    q.int8_linear = None
    sys.modules["comfy_kitchen.backends.eager.quantization"] = q
    ck.backends.eager.quantization = q
    return _load("comfy_kitchen.backends.eager.w4a8_int8", BASE + "/backends/eager/w4a8_int8.py"), packed


def read_tensor(path, name, rows):
    with open(path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen))
        info = hdr[name]
        off, end = info["data_offsets"]
        f.seek(8 + hlen + off)
        raw = f.read(end - off)
    dt = {"F16": np.float16, "F32": np.float32, "BF16": None}[info["dtype"]]
    if dt is None:
        u = np.frombuffer(raw, np.uint16).astype(np.uint32) << 16
        arr = u.view(np.float32)
    else:
        arr = np.frombuffer(raw, dt).astype(np.float32)
    return torch.from_numpy(arr.reshape(info["shape"]))[:rows].contiguous(), info


def main():
    w4a8, packed = load_reference()
    w, info = read_tensor(CKPT, TENSOR, ROWS)
    print(f"{TENSOR}: {tuple(info['shape'])} {info['dtype']} -> using {tuple(w.shape)}")
    k = w.shape[1]
    group, convrot = 16, 256

    for bits in (3, 5):
        # returns (packed, s_rel, s_channel, correction, codebook)
        qdata, s_rel, s_ch, corr, cb = w4a8.quantize_w4a8_int8_weight(
            w, group_size=group, convrot_groupsize=convrot, bits=bits)
        q8 = w4a8._dequant_int4_grouped_to_int8(qdata, s_rel, cb, group)
        ref = w4a8.dequantize_w4a8_int8_weight(
            qdata, s_rel, s_ch, cb, None, group_size=group,
            convrot_groupsize=convrot, output_dtype=torch.float32)

        # the quantiser's own round-trip must be sane before it can be a reference
        cos_self = torch.nn.functional.cosine_similarity(
            ref.flatten(), w.flatten(), dim=0).item()
        print(f"  bits={bits} qdata={tuple(qdata.shape)} s_rel={tuple(s_rel.shape)} "
              f"cb={'none' if cb is None else tuple(cb.shape)} q8_absmax={int(q8.abs().max())} "
              f"roundtrip_cos={cos_self:.8f}")

        path = f"{OUT}/w35_real_b{bits}.bin"
        with open(path, "wb") as f:
            f.write(b"W35P")
            f.write(struct.pack("<6I", w.shape[0], k, bits, group, convrot, 0 if cb is None else cb.numel()))
            f.write(qdata.view(torch.uint8).numpy().tobytes())
            f.write(s_rel.view(torch.uint8).numpy().tobytes())
            f.write(s_ch.numpy().astype("<f4").tobytes())
            f.write(q8.numpy().astype("i1").tobytes())
            if cb is not None:
                f.write(cb.numpy().astype("<f4").tobytes())
            f.write(ref.numpy().astype("<f4").tobytes())
        print(f"  wrote {path}")


if __name__ == "__main__":
    main()
