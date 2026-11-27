import sys, os
sys.path.insert(0, "D:/code/Wan2GP")
os.chdir("D:/code/Wan2GP")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

sd = load_file("D:/code/Wan2GP/ckpts/MiniMax-H3-Turbo-MERGED.safetensors")

# Find adaln keys
adaln_keys = [k for k in sd.keys() if "adaln" in k and "blocks.0" in k]
print("AdaLN keys for block 0:")
for k in adaln_keys:
    print(f"  {k}: {sd[k].shape}")

# Find the adaln_proj key
for k in sd.keys():
    if "adaln" in k and "blocks.0" in k and "linear" in k:
        print(f"\nFound: {k}: {sd[k].shape}")
