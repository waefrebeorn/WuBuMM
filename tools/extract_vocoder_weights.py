#!/usr/bin/env python3
"""
extract_vocoder_weights.py — Extract vocoder weights from safetensors to raw binary for C11.
The vocoder is a DAC-style decoder with weight-normalized convolutions.
"""
import os
import numpy as np
from safetensors import safe_open

MODEL_DIR = r"D:/1aivoice/WuBuMM/models/MiniMax-Music3"
VC_PATH = os.path.join(MODEL_DIR, "vocoder", "diffusion_pytorch_model.safetensors")
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "build", "vocoder_weights")

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    
    with safe_open(VC_PATH, framework="pt") as st:
        keys = sorted(st.keys())
        print(f"Total keys: {len(keys)}")
        
        manifest = {}
        for k in keys:
            t = st.get_tensor(k)
            arr = t.numpy().astype(np.float32)
            # Replace dots with underscores for filename
            fname = k.replace(".", "_") + ".bin"
            fpath = os.path.join(OUT_DIR, fname)
            arr.tofile(fpath)
            manifest[k] = {"file": fname, "shape": list(arr.shape), "size": arr.nbytes}
            print(f"  {k}: {tuple(arr.shape)} -> {fname}")
        
        # Save manifest
        import json
        with open(os.path.join(OUT_DIR, "manifest.json"), "w") as f:
            json.dump(manifest, f, indent=2)
        
        total_size = sum(m["size"] for m in manifest.values())
        print(f"\nSaved {len(manifest)} weight files ({total_size/1024/1024:.1f} MB)")

if __name__ == "__main__":
    main()
