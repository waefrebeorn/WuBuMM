
import sys
sys.path.insert(0, "D:/code/Wan2GP")
from safetensors.torch import safe_open

path = "D:/code/Wan2GP/ckpts/Qwen3-VL-32B-Instruct/Qwen3-VL-32B-Instruct-layer50_quanto_bf16_int8.safetensors"
with safe_open(path, framework="pt", device="cpu") as f:
    keys = list(f.keys())
    print(f"Total keys: {len(keys)}")
    # Show first 30 keys
    for k in sorted(keys)[:30]:
        t = f.get_tensor(k)
        print(f"  {k}: {list(t.shape)} {t.dtype}")
    print("...")
    # Show prefixes
    prefixes = set()
    for k in keys:
        parts = k.split('.')
        prefixes.add(parts[0])
    print(f"\nTop-level prefixes: {sorted(prefixes)}")
