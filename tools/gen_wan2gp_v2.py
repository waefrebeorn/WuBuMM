#!/usr/bin/env python3
"""Generate a video using Wan2GP's pipeline, then decode with our VAE."""
import sys, os
os.chdir("D:/code/Wan2GP")
sys.path.insert(0, "D:/code/Wan2GP")

import numpy as np
from pathlib import Path

# Patch transformers imports to avoid version issues
import types
import transformers
for mod_name in ['masking_utils', 'modeling_rope_utils']:
    full = f'transformers.{mod_name}'
    if full not in sys.modules:
        m = types.ModuleType(full)
        setattr(m, 'create_causal_mask', lambda *a, **kw: None)
        setattr(m, 'create_masks_for_generate', lambda *a, **kw: None)
        setattr(m, 'dynamic_rope_update', lambda *a, **kw: None)
        setattr(m, 'ROPE_INIT_FUNCTIONS', {})
        setattr(m, 'rope_config_validation', lambda *a, **kw: None)
        sys.modules[full] = m
        setattr(transformers, mod_name, m)
    else:
        m = sys.modules[full]
        if not hasattr(m, 'create_masks_for_generate'):
            setattr(m, 'create_masks_for_generate', lambda *a, **kw: None)
        if not hasattr(m, 'rope_config_validation'):
            setattr(m, 'rope_config_validation', lambda *a, **kw: None)

# Patch ideogram4 to avoid qwen3_vl import
for mod_name in ['models.ideogram4', 'models.ideogram4.qwen3_vl_transformers']:
    if mod_name not in sys.modules:
        sys.modules[mod_name] = types.ModuleType(mod_name)

print("Initializing Wan2GP...")
from shared.api import init

session = init(root=Path('D:/code/Wan2GP'), cli_args=['--attention','sdpa','--profile','4'])
print("Session initialized")

job = session.submit_task({
    'model_type': 'minimax_h3_fl2va_pruned',
    'prompt': 'a beautiful sunset over mountains with clouds',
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
