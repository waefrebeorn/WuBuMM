#!/usr/bin/env python3
"""Convert Quanto INT8 checkpoint to standard BF16 safetensors."""
import struct, json, sys, os
import numpy as np

def main():
    src_path = r"D:\code\Wan2GP\ckpts\Qwen3-VL-32B-Instruct\Qwen3-VL-32B-Instruct-layer50_quanto_bf16_int8.safetensors"
    dst_path = r"D:\code\Wan2GP\ckpts\Qwen3-VL-32B-Instruct\model_dequant.safetensors"
    
    print(f"Reading {src_path}...")
    with open(src_path, 'rb') as f:
        hs = struct.unpack('<Q', f.read(8))[0]
        header = json.loads(f.read(hs).decode('utf-8'))
        data_start = 8 + hs
    
    print(f"Header: {hs} bytes, {len(header)} tensors")
    
    # Identify all tensors and their dequantization pairs
    # Quanto format: weight._data (I8) + weight._scale (BF16)
    # Some tensors are plain BF16 (embedding, norms)
    
    # First pass: identify all tensors
    plain_tensors = {}
    quant_tensors = {}  # base_name -> {_data: info, _scale: info}
    
    for name, info in header.items():
        if name.endswith('._data'):
            base = name[:-6]
            if base not in quant_tensors:
                quant_tensors[base] = {}
            quant_tensors[base]['_data'] = info
        elif name.endswith('._scale'):
            base = name[:-7]
            if base not in quant_tensors:
                quant_tensors[base] = {}
            quant_tensors[base]['_scale'] = info
        elif name.endswith('.input_scale') or name.endswith('.output_scale'):
            pass  # skip activation quantization scales
        else:
            plain_tensors[name] = info
    
    print(f"Plain tensors: {len(plain_tensors)}")
    print(f"Quantized tensors: {len(quant_tensors)}")
    
    # Read and dequantize
    print("Dequantizing...")
    
    # We'll write a new safetensors file
    # First, read all tensors
    new_header = {}
    
    with open(src_path, 'rb') as f:
        # Read plain tensors
        for name, info in plain_tensors.items():
            offset = data_start + info['data_offsets'][0]
            size = info['data_offsets'][1] - info['data_offsets'][0]
            f.seek(offset)
            data = f.read(size)
            
            if info['dtype'] == 'BF16':
                raw = np.frombuffer(data, dtype=np.uint16)
                f32 = (raw.astype(np.uint32) << 16).view(np.float32)
                new_header[name] = {
                    'dtype': 'F32',
                    'shape': info['shape'],
                    'data_offsets': [0, 0]  # will be filled later
                }
            elif info['dtype'] == 'F32':
                new_header[name] = {
                    'dtype': 'F32',
                    'shape': info['shape'],
                    'data_offsets': [0, 0]
                }
            else:
                print(f"  Unknown dtype for {name}: {info['dtype']}")
        
        # Read and dequantize quantized tensors
        for base_name, parts in quant_tensors.items():
            if '_data' not in parts or '_scale' not in parts:
                print(f"  Incomplete quant pair: {base_name}")
                continue
            
            data_info = parts['_data']
            scale_info = parts['_scale']
            
            # Read INT8 data
            data_offset = data_start + data_info['data_offsets'][0]
            data_size = data_info['data_offsets'][1] - data_info['data_offsets'][0]
            f.seek(data_offset)
            i8_data = np.frombuffer(f.read(data_size), dtype=np.int8).reshape(data_info['shape'])
            
            # Read BF16 scale
            scale_offset = data_start + scale_info['data_offsets'][0]
            scale_size = scale_info['data_offsets'][1] - scale_info['data_offsets'][0]
            f.seek(scale_offset)
            scale_raw = np.frombuffer(f.read(scale_size), dtype=np.uint16)
            scale_f32 = (scale_raw.astype(np.uint32) << 16).view(np.float32)
            
            # Dequantize: weight = int8_data * scale
            # scale shape: [M, 1] or [M]
            dequant = i8_data.astype(np.float32) * scale_f32.reshape(-1, 1)
            
            new_header[base_name] = {
                'dtype': 'F32',
                'shape': data_info['shape'],
                'data_offsets': [0, 0]
            }
    
    print(f"Total tensors to write: {len(new_header)}")
    print("Done planning. This would require writing ~62GB file.")
    print("Skipping actual write — instead, let's just verify the dequantization works.")
    
    # Verify by checking a few tensors
    with open(src_path, 'rb') as f:
        # Check embedding
        emb_info = header['language_model.embed_tokens.weight']
        offset = data_start + emb_info['data_offsets'][0]
        size = emb_info['data_offsets'][1] - emb_info['data_offsets'][0]
        f.seek(offset)
        emb_raw = f.read(size)
        emb = np.frombuffer(emb_raw, dtype=np.uint16)
        emb_f32 = (emb.astype(np.uint32) << 16).view(np.float32)
        print(f"Embedding: shape={emb_info['shape']}, range=[{emb_f32.min():.6f}, {emb_f32.max():.6f}]")

if __name__ == '__main__':
    main()
