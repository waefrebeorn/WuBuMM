#!/usr/bin/env python3
"""Convert INT8 H3 checkpoint to FP16. Load all, process, write."""
import os, time, json, struct
import numpy as np
import torch
from safetensors import safe_open

BASE_PATH = "D:/code/Wan2GP/ckpts/MiniMax-H3-FL2VA-pruned_rank8_int8_convrot.safetensors"
OUT_PATH = "D:/code/Wan2GP/ckpts/MiniMax-H3-FL2VA-fp16.safetensors"

print(f"Converting {BASE_PATH}")
t0 = time.time()

# Load everything in one pass
all_tensors = {}
scales = {}

with safe_open(BASE_PATH, framework="pt") as f:
    keys = list(f.keys())
    for i, k in enumerate(keys):
        t = f.get_tensor(k)
        if k.endswith("_scale"):
            scales[k] = t.float()
        else:
            all_tensors[k] = t
        if (i+1) % 100 == 0:
            print(f"  Loaded {i+1}/{len(keys)}")

print(f"Loaded {len(all_tensors)} tensors, {len(scales)} scales")

# Build header and write
dtype_to_size = {"F16": 2, "F32": 4, "BF16": 2}
dtype_map = {"float16": "F16", "float32": "F32", "bfloat16": "BF16", "int8": "F16"}

weight_keys = list(all_tensors.keys())
header = {}
data_offset = 0

for k in weight_keys:
    t = all_tensors[k]
    if t.dtype == torch.int8:
        out_dtype = "F16"
    elif t.dtype == torch.float32:
        out_dtype = "F32"
    elif t.dtype == torch.bfloat16:
        out_dtype = "BF16"
    else:
        out_dtype = "F16"
    
    num_elements = t.numel()
    byte_size = num_elements * dtype_to_size[out_dtype]
    header[k] = {"dtype": out_dtype, "shape": list(t.shape), "data_offsets": [data_offset, data_offset + byte_size]}
    data_offset += byte_size

header_json = json.dumps(header, separators=(',', ':'))
header_bytes = header_json.encode('utf-8')
print(f"Data: {data_offset/1024/1024:.0f} MB")

with open(OUT_PATH, 'wb') as f:
    f.write(struct.pack('<Q', len(header_bytes)))
    f.write(header_bytes)
    
    for count, k in enumerate(weight_keys):
        t = all_tensors[k]
        scale_key = k + "_scale"
        
        if scale_key in scales:
            w_fp16 = (t.float() * scales[scale_key].float()).half()
            f.write(w_fp16.numpy().tobytes())
            del w_fp16
        elif t.dtype == torch.bfloat16:
            f.write(t.view(torch.uint16).numpy().tobytes())
        else:
            f.write(t.numpy().tobytes())
        
        del all_tensors[k]
        
        if (count + 1) % 100 == 0:
            print(f"  Written {count+1}/{len(weight_keys)} ({time.time()-t0:.0f}s)")

size_mb = os.path.getsize(OUT_PATH) / 1024 / 1024
print(f"Done in {time.time()-t0:.1f}s ({size_mb:.0f} MB)")
