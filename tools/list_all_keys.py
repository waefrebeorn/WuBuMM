
import sys
sys.path.insert(0, "D:/code/Wan2GP")
from safetensors.torch import safe_open

with safe_open("D:/code/Wan2GP/ckpts/MiniMax-H3-Turbo-MERGED.safetensors", framework="pt", device="cpu") as f:
    keys = list(f.keys())
    print(f"Total keys: {len(keys)}")
    # Print first 50 keys
    for k in sorted(keys)[:50]:
        t = f.get_tensor(k)
        print(f"  {k}: {list(t.shape)} {t.dtype}")
    print("...")
    # Print all unique prefixes
    prefixes = set()
    for k in keys:
        parts = k.split('.')
        if len(parts) >= 2:
            prefixes.add('.'.join(parts[:2]))
        else:
            prefixes.add(parts[0])
    print(f"\nUnique prefixes ({len(prefixes)}):")
    for p in sorted(prefixes):
        print(f"  {p}")
