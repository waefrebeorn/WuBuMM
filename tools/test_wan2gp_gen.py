#!/usr/bin/env python3
"""Check what Wan2GP's DiT produces for a simple test."""
import sys, os
os.chdir("D:/code/Wan2GP")
sys.path.insert(0, "D:/code/Wan2GP")

import numpy as np
import torch

# Generate the same random seed as our C code
# Our C code uses gauss_rand() which is rand() based
# Let's just check what the DiT output distribution should look like

# The DiT takes random noise as input (sigma[0] = 1.0 for first step)
# and produces denoised output after 4 steps

# For a proper test, let's use Wan2GP to generate a real output
from shared.api import init
from pathlib import Path

print("Initializing Wan2GP...")
session = init(root=Path('D:/code/Wan2GP'), cli_args=['--attention','sdpa','--profile','4'])

job = session.submit_task({
    'model_type': 'minimax_h3_fl2va_pruned',
    'prompt': 'a cat',
    'resolution': '448x256',
    'num_inference_steps': 4,
    'video_length': 28,
    'duration_seconds': 2,
    'force_fps': 24,
})

print("Waiting for result...")
result = job.result()
print("Done!")
print("Files:", result.generated_files)

# Also get the latent
# We need to hook into the pipeline to capture the latent before VAE decode
