#!/usr/bin/env python3
"""Generate video using Wan2GP with compatibility patches."""
import sys, os
os.chdir("D:/code/Wan2GP")
sys.path.insert(0, "D:/code/Wan2GP")

# CRITICAL: Patch transformers with missing symbols BEFORE any imports
import transformers
import types

# Add HybridCache if missing (diffusers 0.36.0 needs it)
if not hasattr(transformers, 'HybridCache'):
    # Create a dummy HybridCache class
    class HybridCache:
        def __init__(self, *args, **kwargs):
            raise NotImplementedError("HybridCache is a stub")
    transformers.HybridCache = HybridCache
    # Also add to the module's __all__ if it exists
    if hasattr(transformers, '__all__'):
        if 'HybridCache' not in transformers.__all__:
            transformers.__all__.append('HybridCache')

# Add other potentially missing symbols
for name in ['create_sliding_window_causal_mask', 'create_masks_for_generate']:
    if not hasattr(transformers, 'masking_utils'):
        mu = types.ModuleType('transformers.masking_utils')
        setattr(transformers, 'masking_utils', mu)
        sys.modules['transformers.masking_utils'] = mu
    if not hasattr(transformers.masking_utils, name):
        setattr(transformers.masking_utils, name, lambda *a, **kw: None)

if not hasattr(transformers, 'modeling_rope_utils'):
    mru = types.ModuleType('transformers.modeling_rope_utils')
    setattr(transformers, 'modeling_rope_utils', mru)
    sys.modules['transformers.modeling_rope_utils'] = mru
for name in ['rope_config_validation', 'dynamic_rope_update', 'ROPE_INIT_FUNCTIONS']:
    if not hasattr(transformers.modeling_rope_utils, name):
        setattr(transformers.modeling_rope_utils, name, {} if name == 'ROPE_INIT_FUNCTIONS' else lambda *a, **kw: None)

# Patch diffusers to skip the HybridCache check
import diffusers.utils.import_utils as duif
if hasattr(duif, '_LazyModule'):
    original_getattr = duif._LazyModule.__getattr__
    def patched_getattr(self, name):
        if name == 'HybridCache':
            return transformers.HybridCache
        try:
            return original_getattr(self, name)
        except:
            return None
    duif._LazyModule.__getattr__ = patched_getattr

print("Patches applied. Initializing Wan2GP...")

from pathlib import Path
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
