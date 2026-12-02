#!/usr/bin/env python3
"""Generate W3A8 / W5A8 dequant parity vectors from comfy-kitchen itself.

Why this exists: ComfyUI v0.47.0 added w3/w5 quantisation (comfy-kitchen's
AsymW4A8Int8Layout at 3 and 5 bits). The C11 engine must be able to load those checkpoints, and the
ONLY acceptable reference is the library that wrote them -- not a re-implementation of its README.

comfy-kitchen 0.2.42's package __init__ imports the CUDA backend and fails against torch 2.6, so this
loader pulls the two pure-Python modules out by path with stub parents. The rotation used by the
reference is comfy-kitchen's own `_build_hadamard` + `_rotate_weight` from int8_utils (the same two
calls `rotate_int8_convrot_weight` makes), never a local re-derivation.

Output: build/w35_ref_b{bits}.bin
    magic  "W35P" | u32 n | u32 k | u32 bits | u32 group | u32 convrot | u32 cb_levels
    qdata  u8  [n, k*bits/8]
    s_rel  u8  [n, k/group]     (float8 e4m3fn bit patterns)
    s_ch  f32 [n]
    cb     f32 [cb_levels]      (empty when cb_levels == 0)
    ref    f32 [n, k]           (dequantized + ConvRot inverse, float32)
"""
import importlib.util
import struct
import sys
import types

import torch

BASE = "C:/Users/eman5/WuBuMM/.ck042/comfy_kitchen"
OUT = "C:/Users/eman5/WuBuMM/build"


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

    # Minimal stand-in for .quantization: exactly the body of
    # comfy_kitchen.backends.eager.quantization.rotate_int8_convrot_weight.
    q = types.ModuleType("comfy_kitchen.backends.eager.quantization")

    def rotate_int8_convrot_weight(weight, group_size):
        h = int8u._build_hadamard(group_size, device=weight.device, dtype=weight.dtype)
        return int8u._rotate_weight(weight, h, group_size)

    q.rotate_int8_convrot_weight = rotate_int8_convrot_weight
    q.int8_linear = None
    sys.modules["comfy_kitchen.backends.eager.quantization"] = q
    ck.backends.eager.quantization = q

    w4a8 = _load("comfy_kitchen.backends.eager.w4a8_int8", BASE + "/backends/eager/w4a8_int8.py")
    return w4a8, packed, int8u


def main():
    w4a8, packed, int8u = load_reference()
    print("comfy-kitchen bits:", w4a8._SUPPORTED_BITS, "| LUT8:", packed._FIXED_LUT8)

    torch.manual_seed(1234)
    n, k, group, convrot = 8, 256, 16, 256

    for bits in (3, 5, 4, 6):
        levels = 1 << bits
        codes = torch.randint(0, levels, (n, k), dtype=torch.int32)
        qdata = packed._pack_codes(codes, bits).contiguous()
        assert qdata.shape == (n, k * bits // 8), qdata.shape

        if bits in (3, 4):
            cb = packed.default_w4a8_codebook(8 if bits == 3 else 16,
                                              device=torch.device("cpu"))
        else:
            cb = None

        # Relative group scales are expressed in INT8 units: level*s_rel is rounded to the int8 grid,
        # so s_rel must span many int8 counts or every code rounds to zero (a real quantizer picks it
        # from the group step). s_channel then converts the int8 grid to weight units.
        s_rel = (torch.rand(n, k // group, dtype=torch.float32) * 28.0 + 4.0).to(torch.float8_e4m3fn)
        s_ch = torch.rand(n, dtype=torch.float32) * 0.008 + 0.001

        q8 = w4a8._dequant_int4_grouped_to_int8(qdata, s_rel, cb, group)
        assert q8.dtype == torch.int8 and q8.shape == (n, k)

        ref = w4a8.dequantize_w4a8_int8_weight(
            qdata, s_rel, s_ch, cb, None,
            group_size=group, convrot_groupsize=convrot, output_dtype=torch.float32)
        assert ref.shape == (n, k)

        # sanity: the codes we packed must round-trip through their own unpacker
        back = packed._unpack_codes(qdata, k, bits)
        assert torch.equal(back, codes), f"codec round-trip failed at {bits} bits"

        path = f"{OUT}/w35_ref_b{bits}.bin"
        with open(path, "wb") as f:
            f.write(b"W35P")
            f.write(struct.pack("<6I", n, k, bits, group, convrot, 0 if cb is None else cb.numel()))
            f.write(qdata.view(torch.uint8).numpy().tobytes())
            f.write(s_rel.view(torch.uint8).numpy().tobytes())
            f.write(s_ch.numpy().astype("<f4").tobytes())
            f.write(q8.numpy().astype("i1").tobytes())
            if cb is not None:
                f.write(cb.numpy().astype("<f4").tobytes())
            f.write(ref.numpy().astype("<f4").tobytes())
        nz = int((q8 != 0).sum())
        print(f"wrote {path}: bits={bits} qstride={qdata.numel()//n}B q8_nonzero={nz}/{n*k} "
              f"q8_absmax={int(q8.abs().max())} ref_norm={ref.norm():.4f}")


if __name__ == "__main__":
    main()
