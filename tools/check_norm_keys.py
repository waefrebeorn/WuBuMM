import sys
sys.path.insert(0, "D:/code/Wan2GP")
from safetensors.torch import load_file
sd = load_file("D:/code/Wan2GP/ckpts/MiniMax-H3-Turbo-MERGED.safetensors")
norm_keys = [k for k in sd.keys() if "norm" in k and "blocks.0" in k]
print("Norm keys for block 0:")
for k in norm_keys:
    print(f"  {k}: {sd[k].shape} {sd[k].dtype}")
