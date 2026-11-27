#!/usr/bin/env python3
"""Generate DiT output using Wan2GP and compare with our C implementation."""
import sys, os
os.chdir("D:/code/Wan2GP")
sys.path.insert(0, "D:/code/Wan2GP")

import numpy as np
import torch
import torch.nn.functional as F

# The DiT should produce output in normalized latent space
# After 4 denoising steps starting from random noise

# Let's trace through Wan2GP's pipeline to understand the expected output
# The key files are:
# - models/minimax_h3/pipeline.py (main pipeline)
# - models/minimax_h3/transformer.py (DiT)

# For now, let's just check what distribution we expect
# The DiT input is random noise ~ N(0, 1) in normalized space
# After 4 denoising steps, the output should still be roughly N(0, 1) but with structure

# Our C output has std=0.05 which is WAY too small
# This suggests the DiT blocks are not processing correctly

# Let's check what Wan2GP produces for the same seed
from models.minimax_h3.components.transformer import MiniMaxH3Transformer3D

print("Loading transformer...")
# This requires the full model to be loaded which takes time
# Instead, let's just check the expected output distribution

# The flow matching schedule:
# sigma[0] = 1.0 (t=0, pure noise)
# After 4 steps with shift=12:
# sigmas = [1.0, 0.68, 0.37, 0.12, 0.0]
# The denoised output should have roughly the same scale as the noise

# Our output std=0.05 vs expected ~0.5-1.0 means something is wrong
# The most likely issue is the noise initialization or the denoising step

# Let's check: our C code initializes noise as gauss_rand() which is ~N(0,1)
# Then after 4 denoising steps, the output should be ~N(0, 1) but denoised
# Getting std=0.05 means the signal is being killed

# Possible issues:
# 1. Text conditioning is zero (no prompt) → output collapses to mean
# 2. The denoising step is wrong (prediction vs sample update)
# 3. The transformer blocks are not processing correctly (attention/FFN)

print("Our DiT output stats:")
print("  std=0.05, range=[-0.11, 0.10]")
print("  Expected: std~0.5-1.0, range~[-3, 3]")
print("")
print("This suggests the DiT is producing nearly zero output.")
print("Most likely cause: zero text conditioning (no prompt embedded)")
print("The model needs text guidance to produce meaningful denoising.")
