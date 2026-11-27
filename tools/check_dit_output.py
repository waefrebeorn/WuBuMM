#!/usr/bin/env python3
"""Generate H3 video using Wan2GP and extract the latent for VAE testing."""
import sys, os
os.chdir("D:/code/Wan2GP")
sys.path.insert(0, "D:/code/Wan2GP")

import numpy as np
import torch
from safetensors.torch import load_file

# Load the DiT checkpoint to understand the expected output distribution
sd = load_file("D:/code/Wan2GP/ckpts/MiniMax-H3-Turbo-MERGED.safetensors")
print("DiT checkpoint keys (first 20):")
for i, k in enumerate(sorted(sd.keys())[:20]):
    print(f"  {k}: {sd[k].shape}")

# The DiT output is in normalized latent space
# After denoising, the output should be roughly N(0, 1) in normalized space
# The VAE expects denormalized latents: output * LATENTS_STD + LATENTS_MEAN

# For a proper test, let's just use Wan2GP to generate a video
# and compare with our VAE output

# Actually, let's use the Wan2GP pipeline to generate a latent
from models.minimax_h3.minimax_h3_main import MiniMaxH3Pipeline

print("\nLoading pipeline...")
# This will take a while to pin models...
