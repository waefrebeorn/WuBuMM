#!/usr/bin/env python3
"""Generate binary manifest for Qwen3-VL safetensors.
Format:
  Header: [magic: uint32 = 0x4D414E42 ("MANB")][n_tensors: uint32]
  For each tensor:
    [name_len: uint32][name: char[name_len]]
    [dtype: uint8] (0=BF16, 1=I8, 2=F32)
    [ndims: uint8][shape: int32[4]] (padded with 0)
    [file_offset: int64][size: int64]
"""
import struct, json, sys

def main():
    json_path = sys.argv[1]
    bin_path = sys.argv[2]
    
    with open(json_path) as f:
        data = json.load(f)
    
    with open(bin_path, 'wb') as f:
        f.write(struct.pack('<II', 0x4D414E42, len(data)))
        for t in data:
            name = t['name'].encode('utf-8')
            f.write(struct.pack('<I', len(name)))
            f.write(name)
            dtype_map = {'BF16': 0, 'I8': 1, 'F32': 2}
            f.write(struct.pack('<B', dtype_map.get(t['dtype'], 0)))
            ndims = len(t['shape'])
            f.write(struct.pack('<B', ndims))
            shape = list(t['shape']) + [0] * (4 - len(t['shape']))
            for s in shape:
                f.write(struct.pack('<i', s))
            f.write(struct.pack('<q', t['offset']))
            f.write(struct.pack('<q', t['size']))
    
    print(f"Binary manifest: {bin_path} ({len(data)} tensors)")

if __name__ == '__main__':
    main()
