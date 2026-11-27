#!/usr/bin/env python3
"""Extract text embeddings from Wan2GP for use in our C DiT pipeline."""
import sys, os
os.chdir("D:/code/Wan2GP")
sys.path.insert(0, "D:/code/Wan2GP")

import numpy as np
import torch
from safetensors.torch import load_file, save_file

# We need to run Wan2GP's text encoder to get embeddings
# For now, let's create a simple test with dummy embeddings

# The text embedding shape is [100, 5376] (text_len=100, hidden_size=5376)
# These are the pre-projected embeddings (after condition_proj + token_refiner)

# For testing, let's use the "warmup" embeddings that Wan2GP generates
# Actually, we need to encode a real prompt

# Let's use Wan2GP's API to generate embeddings
from shared.api import init
from pathlib import Path

print("Initializing Wan2GP (this will take a while)...")
session = init(root=Path('D:/code/Wan2GP'), cli_args=['--attention','sdpa','--profile','4'])

# We need to hook into the pipeline to extract the text embeddings
# For now, let's just generate a video and save the intermediate latent

job = session.submit_task({
    'model_type': 'minimax_h3_fl2va_pruned',
    'prompt': 'a cat',
    'resolution': '448x256',
    'num_inference_steps': 4,
    'video_length': 28,
    'duration_seconds': 2,
    'force_fps': 24,
})

print("Generating...")
result = job.result()
print("Done!")
print("Files:", result.generated_files)
