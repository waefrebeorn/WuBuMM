#!/usr/bin/env python3
"""
export_llm_weights.py — Export Music3 LLM weights from safetensors to raw binary.
LLM is BF16, so we keep it as BF16 (uint16) to save memory.
"""
import torch
import os
import json
import numpy as np
from safetensors import safe_open

MODEL_DIR = r"D:/1aivoice/WuBuMM/models/MiniMax-Music3"
OUT_DIR = r"D:/WuBuMM_build/llm_weights"

def load_shard(shard_path):
    tensors = {}
    with safe_open(shard_path, framework="pt") as st:
        for k in st.keys():
            t = st.get_tensor(k)
            if str(t.dtype) == "torch.bfloat16":
                # Keep as BF16 (uint16) to save disk space — C11 has BF16 GEMM
                tensors[k] = t.view(torch.uint16).numpy()
            else:
                tensors[k] = t.numpy().astype(np.float32)
    return tensors

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    
    all_tensors = {}
    for shard in ["model-00001-of-00004.safetensors", "model-00002-of-00004.safetensors",
                  "model-00003-of-00004.safetensors", "model-00004-of-00004.safetensors"]:
        path = os.path.join(MODEL_DIR, "language_model", shard)
        print(f"Loading {shard}...")
        all_tensors.update(load_shard(path))
    
    print(f"Total tensors: {len(all_tensors)}")
    
    manifest = {}
    for k, arr in all_tensors.items():
        fname = k.replace(".", "_") + ".bin"
        fpath = os.path.join(OUT_DIR, fname)
        arr.tofile(fpath)
        manifest[k] = {"file": fname, "shape": list(arr.shape), "dtype": str(arr.dtype), "bf16": arr.dtype == np.uint16}
    
    with open(os.path.join(OUT_DIR, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    
    total_size = sum(os.path.getsize(os.path.join(OUT_DIR, m["file"])) for m in manifest.values())
    print(f"Exported {len(manifest)} weight files ({total_size/1024/1024:.1f} MB)")
    print(f"Output: {OUT_DIR}")

if __name__ == "__main__":
    main()
