import sys; sys.path.insert(0, "D:/code/Wan2GP")
from safetensors.torch import load_file
import numpy as np
sd = load_file("D:/code/Wan2GP/ckpts/MiniMax-H3-Turbo-MERGED.safetensors")
# Check scale values
s = sd["blocks.0.attn.qkv_proj.weight_scale"]
print(f"qkv_scale shape: {s.shape}, dtype: {s.dtype}")
print(f"qkv_scale range: [{s.min():.6f}, {s.max():.6f}]")
print(f"qkv_scale mean: {s.mean():.6f}")
print(f"First 8 values: {s[:8].tolist()}")
# Check weight values
w = sd["blocks.0.attn.qkv_proj.weight"]
print(f"\nqkv_weight shape: {w.shape}, dtype: {w.dtype}")
print(f"qkv_weight range: [{w.min()}, {w.max()}]")
