#!/usr/bin/env python3
"""Convert INT8 H3 checkpoint to FP16. Only 2 file opens."""
import os, time, json, struct
import numpy as np
import torch
from safetensors import safe_open

BASE_PATH = "D:/code/Wan2GP/ckpts/MiniMax-H3-FL2VA-pruned_rank8_int8_convrot.safetensors"
OUT_PATH = "D:/code/Wan2GP/ckpts/MiniMax-H3-FL2VA-fp16.safetensors"

print(f"Converting {BASE_PATH}")
t0 = time.time()

# Single pass: collect everything we need
scales = {}
shape_dtype = {}
large_keys = []  # Keys that need dequantization

with safe_open(BASE_PATH, framework="pt") as f:
    keys = list(f.keys())
    
    for k in keys:
        t = f.get_tensor(k)
        if k.endswith("_scale"):
            scales[k] = t.float().numpy()
        else:
            shape_dtype[k] = (list(t.shape), str(t.dtype).replace('torch.', ''))
            if t.dtype == torch.int8:
                large_keys.append(k)
        del t

print(f"Collected {len(scales)} scales, {len(shape_dtype)} weight keys, {len(large_keys)} INT8 weights")

# Build header
dtype_to_size = {"F16": 2, "F32": 4, "BF16": 2}
dtype_map = {"float16": "F16", "float32": "F32", "bfloat16": "BF16", "int8": "F16"}

weight_keys = list(shape_dtype.keys())
header = {}
data_offset = 0

for k in weight_keys:
    shape, np_dtype = shape_dtype[k]
    out_dtype = dtype_map.get(np_dtype, "F16")
    num_elements = 1
    for s in shape:
        num_elements *= s
    byte_size = num_elements * dtype_to_size[out_dtype]
    header[k] = {"dtype": out_dtype, "shape": shape, "data_offsets": [data_offset, data_offset + byte_size]}
    data_offset += byte_size

header_json = json.dumps(header, separators=(',', ':'))
header_bytes = header_json.encode('utf-8')
print(f"Data: {data_offset/1024/1024:.0f} MB")

# Write file - single pass for data
with open(OUT_PATH, 'wb') as outf:
    outf.write(struct.pack('<Q', len(header_bytes)))
    outf.write(header_bytes)
    
    # Second (and final) open of the safetensors file
    with safe_open(BASE_PATH, framework="pt") as sf:
        for count, k in enumerate(weight_keys):
            t = sf.get_tensor(k)
            scale_key = k + "_scale"
            
            if scale_key in scales:
                # Dequantize: int8 * scale -> float16
                scale_np = scales[scale_key]
                t_np = t.numpy().astype(np.float32)
                w_fp16 = (t_np * scale_np).astype(np.float16)
                outf.write(w_fp16.tobytes())
                del t_np, w_fp16
            elif t.dtype == torch.bfloat16:
                outf.write(t.view(torch.uint16).numpy().tobytes())
            else:
                outf.write(t.numpy().tobytes())
            
            del t
            
            if (count + 1) % 100 == 0:
                print(f"  {count+1}/{len(weight_keys)} ({time.time()-t0:.0f}s)")

size_mb = os.path.getsize(OUT_PATH) / 1024 / 1024
print(f"Done in {time.time()-t0:.1f}s ({size_mb:.0f} MB)")
