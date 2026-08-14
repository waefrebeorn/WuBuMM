#!/usr/bin/env python3
"""Extract H3 audio VAE weights to binary files for C11 loading."""
import os
import numpy as np
from safetensors.torch import load_file

MODEL_DIR = r"D:/1aivoice/WuBuMM/models/MiniMax-H3/ComfyVAE/vae"
OUT_DIR = r"C:/Users/eman5/WuBuMM/build/h3_audio_vae_weights"

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    
    # Load weights
    weights = load_file(os.path.join(MODEL_DIR, "minimax_h3_audio_vae_fp32.safetensors"))
    
    # Save each weight as raw float32 binary
    manifest = {}
    for name, tensor in weights.items():
        arr = tensor.numpy().astype(np.float32)
        fname = name.replace(".", "_") + ".bin"
        fpath = os.path.join(OUT_DIR, fname)
        arr.tofile(fpath)
        manifest[name] = {"file": fname, "shape": list(arr.shape), "size": arr.nbytes}
        print(f"{name}: {arr.shape} -> {fname}")
    
    # Save manifest
    import json
    with open(os.path.join(OUT_DIR, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    
    total_size = sum(m["size"] for m in manifest.values())
    print(f"\nTotal: {len(manifest)} weights, {total_size/1024/1024:.1f} MB")

if __name__ == "__main__":
    main()
