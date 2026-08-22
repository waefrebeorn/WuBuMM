#!/usr/bin/env python3
"""
export_music3_weights.py — Export RVQ depth decoder and condition encoder weights
to raw binary files for C11 consumption.
"""
# CRITICAL: Fix tokenize module conflict BEFORE any other imports
import sys
import os

if 'PYTHONPATH' in os.environ:
    del os.environ['PYTHONPATH']

# The system Python has a tokenize.py that shadows stdlib's tokenize module
# This breaks linecache which torch needs. Fix by removing any cached version
# and ensuring the stdlib version is used.
for mod in list(sys.modules.keys()):
    if mod == 'tokenize' or mod.startswith('tokenize.'):
        del sys.modules[mod]

# Pre-import the correct tokenize
import importlib
import tokenize as stdlib_tokenize
import builtins
if not hasattr(stdlib_tokenize, 'open'):
    stdlib_tokenize.open = builtins.open
sys.modules['tokenize'] = stdlib_tokenize

import json
import numpy as np

MODEL_DIR = r"D:/1aivoice/WuBuMM/models/MiniMax-Music3"
OUT_DIR = r"D:/WuBuMM_build/music3_weights"

def export_rvq_depth_decoder():
    import torch
    from diffusers import MiniMaxMusic3RVQDepthDecoder
    
    print("Loading RVQ depth decoder...")
    from pathlib import Path
    config_path = Path(MODEL_DIR) / "rvq_depth_decoder" / "config.json"
    weights_path = Path(MODEL_DIR) / "rvq_depth_decoder" / "diffusion_pytorch_model.safetensors"
    
    config = json.loads(config_path.read_text())
    print(f"Config: hidden_size={config['hidden_size']}, layers={config['num_layers']}, codebooks={config['num_codebooks']}")
    
    # Build model
    model_args = {k: v for k, v in config.items() if not k.startswith('_')}
    model = MiniMaxMusic3RVQDepthDecoder(**model_args)
    
    # Load weights
    sd = torch.load(weights_path, map_location='cpu', weights_only=True)
    model.load_state_dict(sd)
    model.eval()
    
    out_dir = Path(OUT_DIR) / "rvq_depth_decoder"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    for name, param in model.named_parameters():
        data = param.detach().numpy().astype(np.float32)
        fname = name.replace('.', '_') + '.bin'
        (out_dir / fname).write_bytes(data.tobytes())
        print(f"  {name}: {list(data.shape)} -> {fname}")
    
    (out_dir / 'config.json').write_text(json.dumps(config, indent=2))
    print(f"Exported to {out_dir}")
    return config

def export_condition_encoder():
    import torch
    from diffusers import MiniMaxMusic3ConditionEncoder
    
    print("Loading condition encoder...")
    from pathlib import Path
    config_path = Path(MODEL_DIR) / "condition_encoder" / "config.json"
    weights_path = Path(MODEL_DIR) / "condition_encoder" / "diffusion_pytorch_model.safetensors"
    
    config = json.loads(config_path.read_text())
    print(f"Config: {config}")
    
    model_args = {k: v for k, v in config.items() if not k.startswith('_')}
    model = MiniMaxMusic3ConditionEncoder(**model_args)
    
    sd = torch.load(weights_path, map_location='cpu', weights_only=True)
    model.load_state_dict(sd)
    model.eval()
    
    out_dir = Path(OUT_DIR) / "condition_encoder"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    for name, param in model.named_parameters():
        data = param.detach().numpy().astype(np.float32)
        fname = name.replace('.', '_') + '.bin'
        (out_dir / fname).write_bytes(data.tobytes())
        print(f"  {name}: {list(data.shape)} -> {fname}")
    
    (out_dir / 'config.json').write_text(json.dumps(config, indent=2))
    print(f"Exported to {out_dir}")
    return config

def main():
    Path(OUT_DIR).mkdir(parents=True, exist_ok=True)
    rvq_config = export_rvq_depth_decoder()
    cond_config = export_condition_encoder()
    print("\n=== DONE ===")

from pathlib import Path
if __name__ == "__main__":
    main()
