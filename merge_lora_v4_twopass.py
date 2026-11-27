#!/usr/bin/env python3
"""Memory-efficient LoRA merge using two-pass approach.
Pass 1: Save modified tensors to a separate safetensors file.
Pass 2: Use Python to merge the two files.
"""
import os, sys, time
import torch
from safetensors import safe_open
from safetensors.torch import save_file

BASE_PATH = "D:/code/Wan2GP/ckpts/MiniMax-H3-FL2VA-pruned_rank8_int8_convrot.safetensors"
LORA_PATH = "D:/code/Wan2GP/ckpts/loras/minimax_h3_turbo_v4_step600_ema.safetensors"
OUT_PATH = "D:/code/Wan2GP/ckpts/MiniMax-H3-Turbo-v4-600EMA-MERGED.safetensors"
TMP_MODIFIED = "D:/code/Wan2GP/ckpts/modified_tensors_tmp.safetensors"

# Step 1: Get LoRA key pairs
print("Scanning...")
with safe_open(LORA_PATH, framework="pt") as f:
    a_keys = {k[:-len(".lora_A.weight")]: k for k in f.keys() if k.endswith(".lora_A.weight")}
    b_keys = {k[:-len(".lora_B.weight")]: k for k in f.keys() if k.endswith(".lora_B.weight")}

common = sorted(set(a_keys.keys()) & set(b_keys.keys()))
with safe_open(BASE_PATH, framework="pt") as f:
    base_keys = set(f.keys())

# Step 2: Process compatible targets and save modified tensors
print("Processing LoRA targets...")
modified = {}
compatible_count = 0
t0 = time.time()

for prefix in common:
    weight_key = prefix + ".weight"
    if weight_key not in base_keys:
        continue
    scale_key = weight_key + "_scale"
    
    # Load LoRA
    with safe_open(LORA_PATH, framework="pt") as f:
        a = f.get_tensor(a_keys[prefix]).float()
        b = f.get_tensor(b_keys[prefix]).float()
    
    # Load base
    with safe_open(BASE_PATH, framework="pt") as f:
        w = f.get_tensor(weight_key)
        scale = f.get_tensor(scale_key) if scale_key in base_keys else None
    
    # Shape check
    if w.shape[0] != b.shape[0] or w.shape[1] != a.shape[1]:
        del a, b, w
        if scale is not None: del scale
        continue
    
    # Dequantize
    if scale is not None:
        w_fp32 = w.float() * scale.float()
    else:
        w_fp32 = w.float()
    
    # Apply LoRA
    w_new = w_fp32 + (b @ a)
    
    # Re-quantize
    if scale is not None:
        w_abs_max = w_new.abs().max(dim=1, keepdim=True)[0]
        new_scale = (w_abs_max / 127.0).clamp(min=1e-8)
        w_int8 = torch.round(w_new / new_scale).clamp(-127, 127).to(torch.int8)
        modified[weight_key] = w_int8
        modified[scale_key] = new_scale.squeeze().to(torch.float32)
    else:
        modified[weight_key] = w_new.to(torch.bfloat16)
    
    compatible_count += 1
    del a, b, w_fp32, w_new
    if scale is not None:
        del w, scale
    
    if compatible_count % 50 == 0:
        print(f"  {compatible_count} done...")

print(f"  {compatible_count} targets merged in {time.time()-t0:.1f}s")

# Save modified tensors to temp file
print(f"Saving modified tensors to: {TMP_MODIFIED}")
save_file(modified, TMP_MODIFIED)
del modified  # Free memory!

# Step 3: Stream base tensors to output, replacing modified ones
print(f"Creating merged checkpoint: {OUT_PATH}")
result = {}
with safe_open(BASE_PATH, framework="pt") as f:
    for k in f.keys():
        if k not in modified:  # Not modified, copy as-is
            result[k] = f.get_tensor(k)

# Add modified tensors
with safe_open(TMP_MODIFIED, framework="pt") as f:
    for k in f.keys():
        result[k] = f.get_tensor(k)

# Save final
print(f"Saving {len(result)} tensors...")
t0 = time.time()
save_file(result, OUT_PATH)
size_mb = os.path.getsize(OUT_PATH) / 1024 / 1024
print(f"  Saved in {time.time()-t0:.1f}s ({size_mb:.0f} MB)")

# Cleanup temp
os.remove(TMP_MODIFIED)
print("DONE")
