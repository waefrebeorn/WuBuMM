import sys
sys.path.insert(0, "D:/code/Wan2GP")
from safetensors.torch import load_file
import numpy as np
sd = load_file("D:/code/Wan2GP/ckpts/MiniMax-H3-video_vae_fp16.safetensors")

# Check to_qkv weight shape
w = sd["decoder.transformer_blocks.0.attn.to_qkv.weight"]
print("to_qkv weight shape:", w.shape)
print("to_qkv weight dtype:", w.dtype)
print("First 8 values:", w[:8].tolist())

# Check x_embedder weight
w_xe = sd["decoder.x_embedder.weight"]
print("\nx_embedder weight shape:", w_xe.shape)
print("First 8 values:", w_xe[:8].tolist())

# Check norm1 weight
w_n1 = sd["decoder.transformer_blocks.0.norm1.weight"]
print("\nnorm1 weight shape:", w_n1.shape)
print("First 8 values:", w_n1[:8].tolist())
