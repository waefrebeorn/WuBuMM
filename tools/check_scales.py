import sys
sys.path.insert(0, "D:/code/Wan2GP")
from safetensors.torch import load_file

sd = load_file("D:/code/Wan2GP/ckpts/MiniMax-H3-Turbo-MERGED.safetensors")

# Find scale keys
scale_keys = sorted([k for k in sd if 'scale' in k])
print(f"Scale keys ({len(scale_keys)}):")
for k in scale_keys[:20]:
    print(f"  {k}: {sd[k].shape}")
