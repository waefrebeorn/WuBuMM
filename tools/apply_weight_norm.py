#!/usr/bin/env python3
"""
apply_weight_norm.py — Apply weight normalization to vocoder weights.
Converts weight_g, weight_v → weight (normalized) for C11 inference.
Weight normalization: w = g * v / ||v||
"""
import os
import json
import numpy as np

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "build", "vocoder_weights")

def apply_wn(weight_g, weight_v):
    """Apply weight normalization: w = g * v / ||v||
    weight_g: [out_ch, 1, 1]
    weight_v: [out_ch, in_ch, k]
    Returns: [out_ch, in_ch, k] normalized weights
    """
    out_ch = weight_g.shape[0]
    # Reshape g to [out_ch, 1, 1] for broadcasting
    g = weight_g.reshape(out_ch, 1, 1)
    # Compute norm of v per output channel
    v_norm = np.linalg.norm(weight_v.reshape(out_ch, -1), axis=1, keepdims=True)
    v_norm = v_norm.reshape(out_ch, 1, 1)
    # Normalize: w = g * v / ||v||
    w = g * weight_v / (v_norm + 1e-12)
    return w.astype(np.float32)

def main():
    manifest_path = os.path.join(OUT_DIR, "manifest.json")
    with open(manifest_path) as f:
        manifest = json.load(f)
    
    # Find all weight_g/weight_v pairs
    keys = sorted(manifest.keys())
    wn_pairs = []
    for k in keys:
        if "weight_g" in k:
            v_key = k.replace("weight_g", "weight_v")
            if v_key in manifest:
                wn_pairs.append((k, v_key))
    
    print(f"Found {len(wn_pairs)} weight normalization pairs")
    
    for g_key, v_key in wn_pairs:
        g_path = os.path.join(OUT_DIR, g_key.replace(".", "_") + ".bin")
        v_path = os.path.join(OUT_DIR, v_key.replace(".", "_") + ".bin")
        
        g = np.fromfile(g_path, dtype=np.float32)
        v = np.fromfile(v_path, dtype=np.float32)
        
        # Reshape
        g_shape = manifest[g_key]["shape"]
        v_shape = manifest[v_key]["shape"]
        g = g.reshape(g_shape)
        v = v.reshape(v_shape)
        
        # Apply weight normalization
        w = apply_wn(g, v)
        
        # Save normalized weight
        out_key = g_key.replace("weight_g", "weight")
        out_fname = out_key.replace(".", "_") + ".bin"
        out_path = os.path.join(OUT_DIR, out_fname)
        w.tofile(out_path)
        print(f"  {g_key} + {v_key} → {out_fname}: {w.shape}")
    
    print(f"\nDone! Normalized weights saved to {OUT_DIR}")

if __name__ == "__main__":
    main()
