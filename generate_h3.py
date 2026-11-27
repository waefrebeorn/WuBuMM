#!/usr/bin/env python3
"""Generate H3 video using Wan2GP model loading + custom pipeline"""
import sys, os, json, struct, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, r'D:\code\Wan2GP')

print("=== H3 Video Generation ===")
print(f"CUDA: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name}")
    print(f"VRAM: {props.total_memory / 1024**3:.1f} GB")

# Load pre-computed text conditioning [71, 5376]
print("\nLoading text conditioning...")
with open(r'C:\Users\eman5\WuBuMM\build\h3_conditioned.f32', 'rb') as f:
    seq, hidden_dim = np.frombuffer(f.read(8), dtype=np.int32)
    text_embeds = np.frombuffer(f.read(), dtype=np.float32).reshape(seq, hidden_dim)
print(f"Text embeds: {text_embeds.shape} (seq={seq}, dim={hidden_dim})")
print(f"Range: [{text_embeds.min():.4f}, {text_embeds.max():.4f}]")

# Convert to torch tensor
text_embeds_t = torch.from_numpy(text_embeds).float()  # [71, 5376]
print(f"Tensor: {text_embeds_t.shape}, device={text_embeds_t.device}")

# Load H3 transformer weights (INT8 quantized)
h3_path = r'D:\code\Wan2GP\ckpts\MiniMax-H3-FL2VA-pruned_rank8_int8_convrot.safetensors'
print(f"\nLoading H3 transformer from {h3_path}...")

with open(h3_path, 'rb') as f:
    hs = struct.unpack('<Q', f.read(8))[0]
    header = json.loads(f.read(hs))
    data_start = 8 + hs

print(f"H3 checkpoint: {len(header)} tensors")

# Count condition_proj and token_refiner tensors
cond_count = sum(1 for k in header if 'condition_proj' in k or 'token_refiner' in k)
print(f"  condition_proj + token_refiner tensors: {cond_count}")

# Count DiT blocks
block_count = len(set(k.split('.blocks.')[1].split('.')[0] for k in header if '.blocks.' in k and k.split('.blocks.')[1].split('.')[0].isdigit()))
print(f"  DiT blocks: {block_count}")

# Check video VAE
vae_path = r'D:\code\Wan2GP\ckpts\MiniMax-H3-video_vae_fp16.safetensors'
print(f"\nVideo VAE: {vae_path}")
print(f"  Exists: {os.path.exists(vae_path)}")
if os.path.exists(vae_path):
    print(f"  Size: {os.path.getsize(vae_path) / 1024**3:.2f} GB")

print("\n=== Challenge ===")
print("The H3 transformer is 33B parameters (20GB INT8).")
print("GPU has 8GB VRAM. Need offloading (mmgp) to run.")
print("Wan2GP already handles this but is a Gradio app.")
print("\nOptions:")
print("1. Use Wan2GP's mmgp to load and run the model")
print("2. Write custom offloading code")
print("3. Use a smaller H3 model (if available)")
print("\nNext: Try to import Wan2GP's pipeline and use it programmatically")
