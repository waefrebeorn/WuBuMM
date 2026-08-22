#!/usr/bin/env python3
"""
export_condition_encoder.py — Export condition encoder weights to raw binary.
"""
import os
import numpy as np
from safetensors import safe_open

MODEL_DIR = r"D:/1aivoice/WuBuMM/models/MiniMax-Music3"
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "build", "condition_weights")

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    
    with safe_open(os.path.join(MODEL_DIR, "condition_encoder", "diffusion_pytorch_model.safetensors"), framework="pt") as st:
        for k in st.keys():
            arr = st.get_tensor(k).numpy().astype(np.float32)
            fname = k.replace(".", "_") + ".bin"
            arr.tofile(os.path.join(OUT_DIR, fname))
            print(f"  {k}: {arr.shape} -> {fname}")
    
    print(f"\nExported to {OUT_DIR}")

if __name__ == "__main__":
    main()
