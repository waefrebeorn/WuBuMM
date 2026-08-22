#!/usr/bin/env python3
"""
export_transformer_weights.py — Export Music3 flow-matching transformer weights
from safetensors to raw binary for C11 consumption.

The transformer architecture (from official code):
  preprocess_conv: [2304, 2304, 1]  (concat 2*128+2048=2304 → 2304)
  proj_in: [2048, 2304]  (concat → hidden)
  time_proj: [128, 1]  (timestep → 128ch Fourier features)
  time_embed.linear_1: [2048, 256] + bias
  time_embed.linear_2: [2048, 2048] + bias
  proj_out: [128, 2048]  (hidden → output)
  postprocess_conv: [128, 128, 1]  (output refinement)
  transformer_blocks.0-35:
    attn.to_q/k/v/out: [2048, 2048]
    ff_in: [16384, 2048] + bias  (2*8192=16384)
    ff_out: [2048, 8192] + bias
    norm1/2 weight/bias: [2048]
"""
import os
import json
import numpy as np
from safetensors import safe_open

MODEL_DIR = r"D:/1aivoice/WuBuMM/models/MiniMax-Music3"
OUT_DIR = r"D:/WuBuMM_build/transformer_weights"

def load_shard(shard_path):
    """Load all tensors from a safetensors shard into a dict."""
    tensors = {}
    with safe_open(shard_path, framework="pt") as st:
        for k in st.keys():
            tensors[k] = st.get_tensor(k).numpy().astype(np.float32)
    return tensors

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    
    # Load both shards
    all_tensors = {}
    for shard in ["diffusion_pytorch_model-00001-of-00002.safetensors",
                  "diffusion_pytorch_model-00002-of-00002.safetensors"]:
        path = os.path.join(MODEL_DIR, "transformer", shard)
        print(f"Loading {shard}...")
        all_tensors.update(load_shard(path))
    
    print(f"Total tensors: {len(all_tensors)}")
    
    # Export structural weights (always F32)
    structural = {
        "preprocess_conv": "preprocess_conv.weight",
        "proj_in": "proj_in.weight",
        "time_proj": "time_proj.weight",
        "time_w1": "time_embed.linear_1.weight",
        "time_b1": "time_embed.linear_1.bias",
        "time_w2": "time_embed.linear_2.weight",
        "time_b2": "time_embed.linear_2.bias",
        "proj_out": "proj_out.weight",
        "postprocess_conv": "postprocess_conv.weight",
    }
    
    manifest = {}
    for name, key in structural.items():
        if key not in all_tensors:
            print(f"  MISSING: {key}")
            continue
        arr = all_tensors[key]
        fname = f"{name}.bin"
        arr.tofile(os.path.join(OUT_DIR, fname))
        manifest[name] = {"file": fname, "shape": list(arr.shape)}
        print(f"  {name}: {arr.shape}")
    
    # Export per-block weights
    NUM_LAYERS = 36
    D = 2048
    FF = 8192
    
    for layer_idx in range(NUM_LAYERS):
        prefix = f"transformer_blocks.{layer_idx}"
        
        # Attention weights
        for attn_name in ["to_q", "to_k", "to_v", "to_out.0"]:
            key = f"{prefix}.attn.{attn_name}.weight"
            if key not in all_tensors:
                print(f"  MISSING: {key}")
                continue
            arr = all_tensors[key]
            fname = f"blk_{layer_idx}_{attn_name.replace('.', '_')}.bin"
            arr.tofile(os.path.join(OUT_DIR, fname))
            manifest[f"blk_{layer_idx}_{attn_name}"] = {"file": fname, "shape": list(arr.shape)}
        
        # FFN weights
        for ffn_name, ffn_key in [("ff_in", f"{prefix}.ff_in"),
                                   ("ff_out", f"{prefix}.ff_out")]:
            w_key = f"{ffn_key}.weight"
            b_key = f"{ffn_key}.bias"
            if w_key in all_tensors:
                arr = all_tensors[w_key]
                fname = f"blk_{layer_idx}_{ffn_name}_w.bin"
                arr.tofile(os.path.join(OUT_DIR, fname))
                manifest[f"blk_{layer_idx}_{ffn_name}_w"] = {"file": fname, "shape": list(arr.shape)}
            if b_key in all_tensors:
                arr = all_tensors[b_key]
                fname = f"blk_{layer_idx}_{ffn_name}_b.bin"
                arr.tofile(os.path.join(OUT_DIR, fname))
                manifest[f"blk_{layer_idx}_{ffn_name}_b"] = {"file": fname, "shape": list(arr.shape)}
        
        # Norm weights
        for norm_name, norm_key in [("norm1_w", f"{prefix}.norm1.weight"),
                                     ("norm1_b", f"{prefix}.norm1.bias"),
                                     ("norm2_w", f"{prefix}.norm2.weight"),
                                     ("norm2_b", f"{prefix}.norm2.bias")]:
            if norm_key in all_tensors:
                arr = all_tensors[norm_key]
                fname = f"blk_{layer_idx}_{norm_name}.bin"
                arr.tofile(os.path.join(OUT_DIR, fname))
                manifest[f"blk_{layer_idx}_{norm_name}"] = {"file": fname, "shape": list(arr.shape)}
    
    # Save manifest
    with open(os.path.join(OUT_DIR, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    
    total_size = sum(os.path.getsize(os.path.join(OUT_DIR, m["file"])) for m in manifest.values())
    print(f"\nExported {len(manifest)} weight files ({total_size/1024/1024:.1f} MB)")
    print(f"Output: {OUT_DIR}")

if __name__ == "__main__":
    main()
