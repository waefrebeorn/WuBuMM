#!/usr/bin/env python3
"""Ultra memory-efficient LoRA merge.
Loads LoRA tensors one at a time, processes immediately.
"""
import os, sys, time
import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

BASE_PATH = "D:/code/Wan2GP/ckpts/MiniMax-H3-FL2VA-pruned_rank8_int8_convrot.safetensors"
LORA_PATH = "D:/code/Wan2GP/ckpts/loras/minimax_h3_turbo_v4_step600_ema.safetensors"
OUT_PATH = "D:/code/Wan2GP/ckpts/MiniMax-H3-Turbo-v4-600EMA-MERGED.safetensors"

# Step 1: Get LoRA key pairs (no tensor loading)
print("Scanning LoRA keys...")
with safe_open(LORA_PATH, framework="pt") as f:
    lora_a_keys = {}
    lora_b_keys = {}
    for k in f.keys():
        if k.endswith(".lora_A.weight"):
            lora_a_keys[k[:-len(".lora_A.weight")]] = k
        elif k.endswith(".lora_B.weight"):
            lora_b_keys[k[:-len(".lora_B.weight")]] = k

common = sorted(set(lora_a_keys.keys()) & set(lora_b_keys.keys()))
print(f"  {len(common)} LoRA pairs")

# Step 2: Get base keys
with safe_open(BASE_PATH, framework="pt") as f:
    base_keys = list(f.keys())

# Step 3: Process each LoRA target one at a time
print("Processing...")
result = {}
modified_keys = set()
t0 = time.time()

# First copy all base tensors that won't be modified
# We need to know which keys will be modified
compatible = []
for prefix in common:
    weight_key = prefix + ".weight"
    if weight_key not in base_keys:
        continue
    # Quick shape check
    with safe_open(BASE_PATH, framework="pt") as f:
        w_shape = f.get_tensor(weight_key).shape
    with safe_open(LORA_PATH, framework="pt") as f:
        a_shape = f.get_tensor(lora_a_keys[prefix]).shape
        b_shape = f.get_tensor(lora_b_keys[prefix]).shape
    if w_shape[0] != b_shape[0] or w_shape[1] != a_shape[1]:
        continue
    compatible.append(prefix)

print(f"  {len(compatible)} compatible targets")

# Build modified key set
for prefix in compatible:
    weight_key = prefix + ".weight"
    scale_key = weight_key + "_scale"
    modified_keys.add(weight_key)
    if scale_key in base_keys:
        modified_keys.add(scale_key)

# Copy unmodified tensors
print("Copying unmodified tensors...")
with safe_open(BASE_PATH, framework="pt") as f:
    for k in base_keys:
        if k not in modified_keys:
            result[k] = f.get_tensor(k)
print(f"  {len(result)} tensors copied")

# Process each compatible target
for i, prefix in enumerate(compatible):
    weight_key = prefix + ".weight"
    scale_key = weight_key + "_scale"
    
    # Load LoRA A and B
    with safe_open(LORA_PATH, framework="pt") as f:
        a = f.get_tensor(lora_a_keys[prefix]).float()
        b = f.get_tensor(lora_b_keys[prefix]).float()
    
    # Load base weight
    with safe_open(BASE_PATH, framework="pt") as f:
        w = f.get_tensor(weight_key)
        scale = f.get_tensor(scale_key) if scale_key in base_keys else None
    
    # Dequantize
    if scale is not None:
        w_fp32 = w.float() * scale.float()
    else:
        w_fp32 = w.float()
    
    # Apply LoRA
    lora_update = b @ a
    w_new = w_fp32 + lora_update
    
    # Re-quantize
    if scale is not None:
        w_abs_max = w_new.abs().max(dim=1, keepdim=True)[0]
        new_scale = (w_abs_max / 127.0).clamp(min=1e-8)
        w_int8 = torch.round(w_new / new_scale).clamp(-127, 127).to(torch.int8)
        result[weight_key] = w_int8
        result[scale_key] = new_scale.squeeze().to(torch.float32)
    else:
        result[weight_key] = w_new.to(torch.bfloat16)
    
    del a, b, w_fp32, w_new, lora_update
    if scale is not None:
        del w, scale
    
    if (i+1) % 20 == 0:
        print(f"  [{i+1}/{len(compatible)}]")

print(f"  Done in {time.time()-t0:.1f}s")

# Save
print(f"Saving to: {OUT_PATH}")
t0 = time.time()
save_file(result, OUT_PATH)
size_mb = os.path.getsize(OUT_PATH) / 1024 / 1024
print(f"  Saved in {time.time()-t0:.1f}s ({size_mb:.0f} MB)")
print("DONE")
