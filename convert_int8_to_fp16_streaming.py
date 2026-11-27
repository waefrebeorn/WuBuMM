#!/usr/bin/env python3
"""Convert INT8 H3 checkpoint to FP16. Pure numpy dequantization."""
import os, time, json, struct
import numpy as np
from safetensors import safe_open

BASE_PATH = "D:/code/Wan2GP/ckpts/MiniMax-H3-FL2VA-pruned_rank8_int8_convrot.safetensors"
OUT_PATH = "D:/code/Wan2GP/ckpts/MiniMax-H3-FL2VA-fp16.safetensors"

print(f"Converting {BASE_PATH}")
t0 = time.time()

# Pass 1: Collect shapes, dtypes, and scales (as numpy)
scales = {}
shape_dtype = {}

with safe_open(BASE_PATH, framework="pt") as f:
    keys = list(f.keys())
    for k in keys:
        t = f.get_tensor(k)
        if k.endswith("_scale"):
            scales[k] = t.float().numpy()  # Keep as numpy
        else:
            shape_dtype[k] = (list(t.shape), str(t.dtype).replace('torch.', ''))
        del t

print(f"Collected {len(scales)} scales, {len(shape_dtype)} weight keys")

# Build header
dtype_to_size = {"F16": 2, "F32": 4, "BF16": 2, "I8": 1}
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
print(f"Header: {len(header_bytes)} bytes")
print("Opening output file...")

# Write file
with open(OUT_PATH, 'wb') as f:
    print("Writing header...")
    f.write(struct.pack('<Q', len(header_bytes)))
    f.write(header_bytes)
    print("Header written. Starting tensor data...")
    
    count = 0
    with safe_open(BASE_PATH, framework="pt") as sf:
        for k in weight_keys:
            if count < 5:
                print(f"  Loading {k}...")
            try:
                scale_key = k + "_scale"
                t = sf.get_tensor(k)
                
                if scale_key in scales:
                    # Dequantize using numpy
                    scale_np = scales[scale_key]
                    # Work in float32 numpy to avoid torch memory issues
                    if t.dtype == torch.int8:
                        t_np = t.numpy().astype(np.float32)
                        del t
                        w_fp16 = (t_np * scale_np).astype(np.float16)
                        del t_np
                    else:
                        w_fp16 = t.float().half().numpy()
                        del t
                    f.write(w_fp16.tobytes())
                    del w_fp16
                else:
                    if t.dtype == torch.bfloat16:
                        f.write(t.view(torch.uint16).numpy().tobytes())
                    elif t.dtype == torch.float32:
                        f.write(t.numpy().tobytes())
                    else:
                        f.write(t.numpy().tobytes())
                    del t
                
            except Exception as e:
                print(f"ERROR at {k}: {e}")
                raise
            
            count += 1
            if count % 50 == 0:
                print(f"  {count}/{len(weight_keys)} ({time.time()-t0:.0f}s)")

size_mb = os.path.getsize(OUT_PATH) / 1024 / 1024
print(f"Done in {time.time()-t0:.1f}s ({size_mb:.0f} MB)")
