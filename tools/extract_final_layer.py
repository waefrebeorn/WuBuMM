#!/usr/bin/env python3
"""extract_final_layer.py — Extract final layer weights from Kijai H3 safetensors."""
import os
import sys
import struct
import numpy as np

def find_safetensors():
    """Find the Kijai H3 safetensors files."""
    # Check Wan2GP's checkpoint dir
    ckpts_dir = r"D:\code\Wan2GP\ckpts"
    for root, dirs, files in os.walk(ckpts_dir):
        for f in sorted(files):
            if 'MiniMax-H3' in f and f.endswith('.safetensors'):
                return os.path.join(root, f)
    return None

def extract_final_layer():
    """Extract final_layer weights."""
    import json
    
    # Find the model index
    ckpts_dir = r"D:\code\Wan2GP\ckpts"
    index_file = None
    for root, dirs, files in os.walk(ckpts_dir):
        for f in files:
            if 'model.safetensors.index.json' in f:
                index_file = os.path.join(root, f)
                break
    
    if not index_file:
        print("ERROR: Could not find model index file")
        return
    
    print(f"Loading index: {index_file}")
    with open(index_file, 'r') as f:
        index = json.load(f)
    
    # Find final_layer weights
    final_weights = {}
    for key, shard in index['weight_map'].items():
        if 'final_layer' in key:
            final_weights[key] = shard
    
    print(f"Found {len(final_weights)} final layer weights:")
    for key, shard in final_weights.items():
        print(f"  {key}: {shard}")
    
    # Load the weights from safetensors
    # For now, just print what we need
    # The final layer has:
    # - final_layer.norm.weight: [5376]
    # - final_layer.video_out.weight: [5376, 96]
    # - final_layer.video_out.bias: [96]
    # - final_layer.adaln_proj.linear.weight: [10752, 5376]
    # - final_layer.adaln_proj.linear.bias: [10752]

if __name__ == "__main__":
    extract_final_layer()
