#!/usr/bin/env python
"""Inspect the ModularPipeline object to find how language_model is exposed."""
import torch, os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
from diffusers import ModularPipeline
pipe = ModularPipeline.from_pretrained(r"D:\1aivoice\WuBuMM\models\MiniMax-Music3")
pipe.load_components(dtype=torch.bfloat16)
print("dir keys:", [k for k in dir(pipe) if not k.startswith('__')][:60])
print("language_model attr:", type(pipe.language_model) if hasattr(pipe, 'language_model') else "NO ATTR")
print("components keys:", list(pipe.components.keys()))
print("has getattr components:", getattr(pipe, 'components', None))
