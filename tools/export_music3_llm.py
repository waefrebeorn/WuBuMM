#!/usr/bin/env python3
"""
export_music3_llm.py — Export Music3 LLM weights from safetensors to binary format
for C consumption. Same format as export_llm_weights.py but for Music3.
"""
import os
import json
import struct
import numpy as np

MODEL_DIR = r"D:/1aivoice/WuBuMM/models/MiniMax-Music3/language_model"
OUT_DIR = r"D:/WuBuMM_build/llm_weights_music3"

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    
    import torch
    
    # Load index
    with open(os.path.join(MODEL_DIR, "model.safetensors.index.json")) as f:
        index = json.load(f)
    
    weight_map = index["weight_map"]
    
    # Group weights by shard
    shards = {}
    for name, shard_file in weight_map.items():
        shards.setdefault(shard_file, []).append(name)
    
    print(f"Total tensors: {len(weight_map)}")
    print(f"Shards: {len(shards)}")
    
    # Export each tensor as BF16 binary
    manifest = {}
    
    for shard_file, names in shards.items():
        print(f"Loading {shard_file}...")
        shard_path = os.path.join(MODEL_DIR, shard_file)
        # Load directly as BF16 to save memory
        from safetensors.torch import load_file
        state_dict = load_file(shard_path, device='cpu')
        
        for name in names:
            tensor = state_dict[name]
            
            # Export as binary (BF16 stored as uint16)
            tensor_bf16 = tensor.to(torch.bfloat16) if tensor.dtype != torch.bfloat16 else tensor
            fname = name.replace('.', '_') + '.bin'
            data = tensor_bf16.view(torch.uint16).numpy()
            data.tofile(os.path.join(OUT_DIR, fname))
            
            manifest[name] = {
                "file": fname,
                "shape": list(data.shape),
            }
            
            print(f"  {name}: {list(data.shape)}")
        
        # Free shard memory
        del state_dict
        import gc
        gc.collect()
    
    # Save manifest
    with open(os.path.join(OUT_DIR, "manifest.json"), 'w') as f:
        json.dump(manifest, f, indent=2)
    
    print(f"\nExported to {OUT_DIR}")

if __name__ == "__main__":
    main()
