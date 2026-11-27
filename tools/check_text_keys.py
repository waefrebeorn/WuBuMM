#!/usr/bin/env python3
import sys; sys.path.insert(0, "D:/code/Wan2GP")
from safetensors.torch import load_file
sd = load_file("D:/code/Wan2GP/ckpts/MiniMax-H3-Turbo-MERGED.safetensors")
text_keys = [k for k in sd if 'text' in k.lower() or 'cond' in k.lower() or 'prompt' in k.lower() or 'emb' in k.lower()]
for k in sorted(text_keys):
    print(f"  {k}: {sd[k].shape} {sd[k].dtype}")
