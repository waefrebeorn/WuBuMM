
import sys
sys.path.insert(0, "D:/code/Wan2GP")
from safetensors.torch import safe_open
import torch

# Use safe_open to avoid loading everything into memory
with safe_open("D:/code/Wan2GP/ckpts/MiniMax-H3-Turbo-MERGED.safetensors", framework="pt", device="cpu") as f:
    keys = list(f.keys())
    text_keys = [k for k in keys if 'text_encoders' in k or 'language_model' in k]
    print(f"Total keys: {len(keys)}")
    print(f"Text encoder keys: {len(text_keys)}")
    for k in sorted(text_keys)[:80]:
        t = f.get_tensor(k)
        print(f"  {k}: {list(t.shape)} {t.dtype}")
    if len(text_keys) > 80:
        print(f"  ... and {len(text_keys)-80} more")
