#!/usr/bin/env python3
"""Generate a latent using Wan2GP's API."""
import sys, os
os.chdir("D:/code/Wan2GP")
sys.path.insert(0, "D:/code/Wan2GP")

# Patch transformers imports
import types
import transformers
if not hasattr(transformers, 'masking_utils'):
    masking_utils = types.ModuleType('transformers.masking_utils')
    masking_utils.create_causal_mask = lambda *a, **kw: None
    sys.modules['transformers.masking_utils'] = masking_utils
    transformers.masking_utils = masking_utils

import numpy as np
from pathlib import Path

print("Initializing Wan2GP...")
from shared.api import init

session = init(root=Path('D:/code/Wan2GP'), cli_args=['--attention','sdpa','--profile','4'])
print("Session initialized")

# Submit a generation job
job = session.submit_task({
    'model_type': 'minimax_h3_fl2va_pruned',
    'prompt': 'a beautiful sunset over the ocean',
    'resolution': '448x256',
    'num_inference_steps': 4,
    'video_length': 28,
    'duration_seconds': 2,
    'force_fps': 8,
})

print("Waiting for result...")
result = job.result()
print("Done!")
print("Files:", result.generated_files)
