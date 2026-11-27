#!/usr/bin/env python3
"""Extract VAE weights from safetensors to F32 files for GPU decoder."""
import json, struct, os
import numpy as np

ckpt_path = r"D:\code\Wan2GP\ckpts\MiniMax-H3-video_vae_fp16.safetensors"
out_dir = r"C:\Users\eman5\WuBuMM\build\vae_weights"
os.makedirs(out_dir, exist_ok=True)

print(f"Reading {ckpt_path}...")
with open(ckpt_path, "rb") as f:
    hs = struct.unpack("<Q", f.read(8))[0]
    header = json.loads(f.read(hs).decode('utf-8'))
    data_start = 8 + hs

print(f"Header: {hs} bytes, {len(header)} tensors")

def extract(name, outname, dtype=None):
    info = header[name]
    if dtype is None:
        dtype = info["dtype"]
    offsets = info["data_offsets"]
    with open(ckpt_path, "rb") as f:
        f.seek(data_start + offsets[0])
        raw = f.read(offsets[1] - offsets[0])
    if dtype == "F16":
        arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32).copy()
    elif dtype == "F32":
        arr = np.frombuffer(raw, dtype=np.float32).copy()
    else:
        raise ValueError(f"Unknown dtype: {dtype}")
    arr.tofile(os.path.join(out_dir, outname))
    print(f"  {name}: {arr.shape} -> {outname}")

# Extract weights
extract("decoder.x_embedder.weight", "x_embed_w.f32")
extract("decoder.x_embedder.bias", "x_embed_b.f32")
extract("decoder.norm_out.weight", "norm_out_w.f32")
extract("decoder.norm_out.bias", "norm_out_b.f32")
extract("decoder.proj_out.weight", "proj_out_w.f32")
extract("decoder.proj_out.bias", "proj_out_b.f32")
extract("post_quant_conv.weight", "post_quant_w.f32")
extract("post_quant_conv.bias", "post_quant_b.f32")
extract("decoder.register_tokens", "reg_tokens.f32")
extract("latents_mean", "latents_mean.f32")
extract("latents_std", "latents_std.f32")

# Per-block weights
for i in range(36):
    prefix = f"decoder.transformer_blocks.{i}"
    extract(f"{prefix}.norm1.weight", f"block_{i}_bn1.f32")
    extract(f"{prefix}.norm2.weight", f"block_{i}_bn2.f32")
    extract(f"{prefix}.attn.to_qkv.weight", f"block_{i}_qkv_w.f32")
    extract(f"{prefix}.attn.to_qkv.bias", f"block_{i}_qkv_b.f32")
    extract(f"{prefix}.attn.to_out.weight", f"block_{i}_out_w.f32")
    extract(f"{prefix}.attn.to_out.bias", f"block_{i}_out_b.f32")
    extract(f"{prefix}.ff.w1.weight", f"block_{i}_w1_w.f32")
    extract(f"{prefix}.ff.w1.bias", f"block_{i}_w1_b.f32")
    extract(f"{prefix}.ff.w2.weight", f"block_{i}_w2_w.f32")
    extract(f"{prefix}.ff.w2.bias", f"block_{i}_w2_b.f32")
    extract(f"{prefix}.scale1", f"block_{i}_scale1.f32")
    extract(f"{prefix}.scale2", f"block_{i}_scale2.f32")

print(f"\nDone! Files in {out_dir}")
print(f"Total files: {len(os.listdir(out_dir))}")
