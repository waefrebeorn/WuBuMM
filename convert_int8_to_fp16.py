#!/usr/bin/env python3
"""Convert INT8 H3 checkpoint to FP16. Minimal memory: process in batches."""
import os, time
import torch
from safetensors import safe_open

BASE_PATH = "D:/code/Wan2GP/ckpts/MiniMax-H3-FL2VA-pruned_rank8_int8_convrot.safetensors"
OUT_PATH = "D:/code/Wan2GP/ckpts/MiniMax-H3-FL2VA-fp16.safetensors"

print(f"Converting {BASE_PATH}")
t0 = time.time()

# Step 1: Identify all keys and their types
print("Scanning...")
with safe_open(BASE_PATH, framework="pt") as f:
    all_keys = list(f.keys())
    
    # Identify INT8 weights and their scales
    weight_keys = []
    scale_keys = {}
    for k in all_keys:
        if k.endswith("_scale"):
            scale_keys[k[:-len("_scale")]] = k
        else:
            weight_keys.append(k)
    
    print(f"  {len(weight_keys)} weight keys, {len(scale_keys)} have scales")

# Step 2: Process in batches of 50, save each batch
batch_size = 50
batch_count = 0
all_results = {}

for i in range(0, len(weight_keys), batch_size):
    batch_keys = weight_keys[i:i+batch_size]
    batch = {}
    
    with safe_open(BASE_PATH, framework="pt") as f:
        for k in batch_keys:
            t = f.get_tensor(k)
            if t.dtype == torch.int8 and k in scale_keys:
                # Load scale and dequantize
                scale = f.get_tensor(scale_keys[k])
                w_fp16 = (t.float() * scale.float()).half()
                batch[k] = w_fp16
            else:
                batch[k] = t
    
    all_results.update(batch)
    del batch
    batch_count += 1
    print(f"  Batch {batch_count}/{(len(weight_keys)+batch_size-1)//batch_size} ({time.time()-t0:.0f}s)")

# Step 3: Save
print(f"Saving {len(all_results)} tensors...")
from safetensors.torch import save_file
save_file(all_results, OUT_PATH)
size_mb = os.path.getsize(OUT_PATH) / 1024 / 1024
print(f"Done in {time.time()-t0:.1f}s ({size_mb:.0f} MB)")
