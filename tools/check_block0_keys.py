import sys
sys.path.insert(0, "D:/code/Wan2GP")
from safetensors.torch import load_file

sd = load_file("D:/code/Wan2GP/ckpts/MiniMax-H3-Turbo-MERGED.safetensors")

# Find ALL keys for block 0
block0_keys = sorted([k for k in sd if k.startswith("blocks.0.")])
print(f"Block 0 keys ({len(block0_keys)}):")
for k in block0_keys:
    print(f"  {k}: {sd[k].shape} {sd[k].dtype}")
