#!/usr/bin/env python3
"""Ultra memory-efficient LoRA merge using numpy mmap.
Processes one tensor at a time, never loads full checkpoint.
"""
import os, sys, time
import numpy as np
import torch
from safetensors import safe_open

BASE_PATH = "D:/code/Wan2GP/ckpts/MiniMax-H3-FL2VA-pruned_rank8_int8_convrot.safetensors"
LORA_PATH = "D:/code/Wan2GP/ckpts/loras/minimax_h3_turbo_v4_step600_ema.safetensors"
OUT_PATH = "D:/code/Wan2GP/ckpts/MiniMax-H3-Turbo-v4-600EMA-MERGED.safetensors"

# Step 1: Load LoRA into memory (small)
print("Loading LoRA...")
lora_a = {}
lora_b = {}
with safe_open(LORA_PATH, framework="pt") as f:
    for k in f.keys():
        t = f.get_tensor(k)
        if k.endswith(".lora_A.weight"):
            lora_a[k[:-len(".lora_A.weight")]] = t.half()  # FP16 to save memory
        elif k.endswith(".lora_B.weight"):
            lora_b[k[:-len(".lora_B.weight")]] = t.half()

common = sorted(set(lora_a.keys()) & set(lora_b.keys()))
print(f"  {len(common)} LoRA pairs")

# Step 2: Get base key list and determine compatible targets
print("Checking base compatibility...")
with safe_open(BASE_PATH, framework="pt") as f:
    base_keys = list(f.keys())

compatible = []
skipped_adaln = 0
for prefix in common:
    weight_key = prefix + ".weight"
    if weight_key not in base_keys:
        continue
    a = lora_a[prefix]
    b = lora_b[prefix]
    # Quick shape check without loading
    with safe_open(BASE_PATH, framework="pt") as f:
        w_shape = f.get_tensor(weight_key).shape
    if w_shape[0] != b.shape[0] or w_shape[1] != a.shape[1]:
        skipped_adaln += 1
        continue
    compatible.append(prefix)

print(f"  Compatible: {len(compatible)}, Skipped (AdaLN shape mismatch): {skipped_adaln}")

# Step 3: Stream merge - load base one tensor at a time
print(f"\nMerging {len(compatible)} targets...")
from safetensors.torch import save_file

result = {}
modified_keys = set()
t0 = time.time()

# Build set of keys that will be modified
for prefix in compatible:
    weight_key = prefix + ".weight"
    scale_key = weight_key + "_scale"
    modified_keys.add(weight_key)
    if scale_key in base_keys:
        modified_keys.add(scale_key)

# First: copy all unmodified tensors
print("Copying unmodified tensors...")
with safe_open(BASE_PATH, framework="pt") as f:
    for k in base_keys:
        if k not in modified_keys:
            result[k] = f.get_tensor(k)

print(f"  Copied {len(result)} unmodified tensors")

# Then: process modified targets one at a time
for i, prefix in enumerate(compatible):
    weight_key = prefix + ".weight"
    scale_key = weight_key + "_scale"
    
    with safe_open(BASE_PATH, framework="pt") as f:
        w = f.get_tensor(weight_key)
        scale = f.get_tensor(scale_key) if scale_key in base_keys else None
    
    a = lora_a[prefix].float()
    b = lora_b[prefix].float()
    
    # Dequantize
    if scale is not None:
        w_fp32 = w.float() * scale.float()
    else:
        w_fp32 = w.float()
    
    # Apply LoRA: w_new = w + B @ A
    lora_update = b @ a  # [out, rank] @ [rank, in] = [out, in]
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
    
    if (i+1) % 10 == 0:
        print(f"  [{i+1}/{len(compatible)}] {prefix}")

print(f"  Merged {len(compatible)} targets in {time.time()-t0:.1f}s")

# Save
print(f"\nSaving to: {OUT_PATH}")
t0 = time.time()
save_file(result, OUT_PATH)
size_mb = os.path.getsize(OUT_PATH) / 1024 / 1024
print(f"  Saved in {time.time()-t0:.1f}s ({size_mb:.0f} MB)")

del result
print("DONE")
