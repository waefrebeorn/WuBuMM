import sys
sys.path.insert(0, "D:/code/Wan2GP")
from safetensors.torch import load_file
sd = load_file("D:/code/Wan2GP/ckpts/MiniMax-H3-Turbo-MERGED.safetensors")
keys = sorted(sd.keys())
# Show first 30 keys
for k in keys[:30]:
    print(f"  {k}: {sd[k].shape}")
print("...")
# Show any with 'block' in name
block_keys = [k for k in keys if 'block' in k.lower()]
print(f"\nKeys with 'block': {len(block_keys)}")
for k in block_keys[:10]:
    print(f"  {k}: {sd[k].shape}")
