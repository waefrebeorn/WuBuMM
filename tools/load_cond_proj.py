#!/usr/bin/env python3
"""Load specific tensors from safetensors without loading the whole file."""
import struct
import json
import numpy as np

def load_safetensor(path, key):
    """Load a single tensor from a safetensors file."""
    with open(path, 'rb') as f:
        header_len = struct.unpack('<Q', f.read(8))[0]
        header = json.loads(f.read(header_len))
        
        if key not in header:
            raise KeyError(f"{key} not found. Available: {list(header.keys())[:10]}")
        
        info = header[key]
        dtype = info['dtype']
        shape = info['shape']
        offset_start, offset_end = info['data_offsets']
        
        # Seek to data
        f.seek(8 + header_len + offset_start)
        raw = f.read(offset_end - offset_start)
        
        if dtype == 'F16':
            arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape)
        elif dtype == 'F32':
            arr = np.frombuffer(raw, dtype=np.float32).reshape(shape)
        elif dtype == 'BF16':
            # BF16 to F32
            raw_u16 = np.frombuffer(raw, dtype=np.uint16)
            arr = (raw_u16.astype(np.uint32) << 16).view(np.float32).reshape(shape)
        else:
            raise ValueError(f"Unsupported dtype: {dtype}")
        
        return arr

# Load condition_proj
dit_path = r'D:\code\Wan2GP\ckpts\MiniMax-H3-FL2VA-pruned_rank8_int8_convrot.safetensors'
cond_w = load_safetensor(dit_path, 'condition_proj.weight')
cond_b = load_safetensor(dit_path, 'condition_proj.bias')
print(f"condition_proj.weight: {cond_w.shape} {cond_w.dtype}")
print(f"condition_proj.bias: {cond_b.shape} {cond_b.dtype}")

# Save for later use
np.save(r'C:\Users\eman5\WuBuMM\build\condition_proj_weight.npy', cond_w)
np.save(r'C:\Users\eman5\WuBuMM\build\condition_proj_bias.npy', cond_b)
print("Saved condition_proj weights")
