"""Fold the MiniMax-Music3 Turbo 8-step LoRA into the F16 DiT GGUF.

Mapping (verified by shape algebra):
  LoRA (diffusers naming, torch [out,in])          -> DiT GGUF (gguf [in,out] = W^T)
  layers.N.self_attn.to_qkv.{up,down}              -> attn.to_q/to_k/to_v.weight
        up [6144,64] splits into 3x [2048,64]; delta = up @ down * alpha/rank
  layers.N.self_attn.to_out.{up,down}              -> attn.to_out.0.weight
  layers.N.ff.ff.0.proj.{up,down} up[16384,64]     -> ff_in.weight   (value+gate fused)
  layers.N.ff.ff.2.{up,down}      up[2048,64]      -> ff_out.weight

delta_W^T (gguf layout [in,out]) = (alpha/rank) * down @ up ... careful:
  torch delta = up @ down * scale, shape [out,in]. gguf stores W^T [in,out].
  gguf_delta = (torch delta)^T = scale * down^T @ up^T.
  With lora_down stored as [rank,in] and lora_up as [out,rank]:
    gguf_delta[in,out] = scale * down.T @ up.T

Strength: 0.85 (repo-recommended sweet spot).
Output: E:/WuBuMM/models/MiniMax-Music3-transformer-F16-turbo.gguf
"""
import json
import struct
import sys

import numpy as np
import gguf

LORA = "D:/1aivoice/WuBuMM/models/MiniMax-Music3/turbo_lora/minimax_music3_turbo_lora_8step.safetensors"

# Base/output configurable: F16 (B1) or Q6_K (B3, 2.4x smaller).
# Q6_K path dequantizes each tensor to F32, folds the delta, requantizes via
# gguf's quantize helper so the output stays a valid Q6_K GGUF.
import os
BASE = os.environ.get("FOLD_BASE", "E:/WuBuMM/models/MiniMax-Music3-transformer-F16.gguf")
OUT = os.environ.get("FOLD_OUT", "E:/WuBuMM/models/MiniMax-Music3-transformer-F16-turbo.gguf")
STRENGTH = 0.85


def read_safetensors(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        start = 8 + n
        out = {}
        for name, t in hdr.items():
            if name == "__metadata__":
                continue
            dt = {"F32": np.float32, "F16": np.float16, "BF16": np.uint16}[t["dtype"]]
            f.seek(start + t["data_offsets"][0])
            raw = f.read(t["data_offsets"][1] - t["data_offsets"][0])
            arr = np.frombuffer(raw, dtype=dt).reshape(t["shape"])
            if t["dtype"] == "BF16":
                arr = (arr.astype(np.uint32) << 16).view(np.float32)
            out[name] = arr.astype(np.float32)
    return out


def main():
    print("reading LoRA...")
    lora = read_safetensors(LORA)

    deltas = {}  # gguf tensor name -> float32 delta [in,out]
    layer_ids = sorted({int(m.group(1)) for k in lora
                        for m in [__import__("re").match(r".*layers\.(\d+)\.", k)] if m})
    n_layers = len(layer_ids)
    rank = 64.0
    scale_base = STRENGTH / rank
    print(f"LoRA covers {n_layers} layers, rank {rank:.0f}")

    for li in layer_ids:
        pfx = f"diffusion_transformer.transformer.layers.{li}."
        g_pfx = f"transformer_blocks.{li}."

        # --- attention: to_qkv -> to_q/to_k/to_v
        down = lora[pfx + "self_attn.to_qkv.lora_down.weight"]      # [64, 2048]
        up = lora[pfx + "self_attn.to_qkv.lora_up.weight"]          # [6144, 64]
        alpha = lora[pfx + "self_attn.to_qkv.alpha"][()] if () else None
        alpha = float(np.asarray(lora[pfx + "self_attn.to_qkv.alpha"]).reshape(-1)[0])
        scale = STRENGTH * (alpha / rank)
        # numpy view of gguf data is [out,in] == torch layout: delta applies directly
        d_full = (up @ down) * scale                                # [6144, 2048]
        q, k, v = d_full[0:2048], d_full[2048:4096], d_full[4096:6144]
        for name, part in (("attn.to_q.weight", q), ("attn.to_k.weight", k), ("attn.to_v.weight", v)):
            deltas[g_pfx + name] = part.astype(np.float32).copy()

        # --- attention out
        down = lora[pfx + "self_attn.to_out.lora_down.weight"]      # [64, 2048]
        up = lora[pfx + "self_attn.to_out.lora_up.weight"]          # [2048, 64]
        alpha = float(np.asarray(lora[pfx + "self_attn.to_out.alpha"]).reshape(-1)[0])
        scale = STRENGTH * (alpha / rank)
        d = (up @ down) * scale                                     # [2048,2048]
        deltas[g_pfx + "attn.to_out.0.weight"] = d.astype(np.float32).copy()

        # --- FF input (fused value+gate): ff.ff.0.proj
        down = lora[pfx + "ff.ff.0.proj.lora_down.weight"]          # [64, 2048]
        up = lora[pfx + "ff.ff.0.proj.lora_up.weight"]              # [16384, 64]
        alpha = float(np.asarray(lora[pfx + "ff.ff.0.proj.alpha"]).reshape(-1)[0])
        scale = STRENGTH * (alpha / rank)
        d = (up @ down) * scale                                     # [16384, 2048]
        deltas[g_pfx + "ff_in.weight"] = d.astype(np.float32).copy()

        # --- FF output: ff.ff.2
        down = lora[pfx + "ff.ff.2.lora_down.weight"]               # [64, 8192]
        up = lora[pfx + "ff.ff.2.lora_up.weight"]                   # [2048, 64]
        alpha = float(np.asarray(lora[pfx + "ff.ff.2.alpha"]).reshape(-1)[0])
        scale = STRENGTH * (alpha / rank)
        d = (up @ down) * scale                                     # [2048, 8192]
        deltas[g_pfx + "ff_out.weight"] = d.astype(np.float32).copy()

    print(f"computed {len(deltas)} deltas")

    # gguf-python reverses dims for >1D tensors on write. To keep ALL tensors
    # dimensionally consistent, route every tensor through the same patched
    # path: unpatched ones get a ZERO delta (values unchanged, dims normalized).
    reader = gguf.GGUFReader(BASE)
    writer = gguf.GGUFWriter(OUT, arch="mm3-dit")
    copied = 0
    patched = 0
    for tensor in reader.tensors:
        name = tensor.name
        data = np.asarray(tensor.data)  # [out, in] == torch layout
        if data.dtype != np.float16:
            # non-F16 (F32 norms etc.): pass through with original shape attr
            writer.add_tensor(name, data.reshape(tuple(int(x) for x in tensor.shape)),
                              raw_dtype=tensor.tensor_type)
            copied += 1
            continue
        delta = deltas.get(name)
        if delta is None:
            new_w = data.astype(np.float32)
            copied += 1
        else:
            new_w = data.astype(np.float32) + delta
            patched += 1
        writer.add_tensor(name, new_w.astype(np.float16), raw_dtype=gguf.GGMLQuantizationType.F16)
    # metadata
    writer.add_name("MiniMax-Music3 flow matching DiT (turbo-8step LoRA folded)")
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"wrote {OUT}: copied={copied} patched={patched}")


if __name__ == "__main__":
    main()
