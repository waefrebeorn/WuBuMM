import sys
sys.path.insert(0, "D:/code/Wan2GP")
print("Loading...", file=sys.stderr)
from safetensors.torch import load_file
sd = load_file("D:/code/Wan2GP/ckpts/MiniMax-H3-Turbo-MERGED.safetensors")
print(f"Loaded {len(sd)} keys", file=sys.stderr)
keys = sorted([k for k in sd if 'transformer_blocks.0.' in k])
for k in keys:
    print(f"  {k}: {sd[k].shape}")
print("Done", file=sys.stderr)
