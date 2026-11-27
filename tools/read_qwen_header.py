
import struct

path = "D:/code/Wan2GP/ckpts/Qwen3-VL-32B-Instruct/Qwen3-VL-32B-Instruct-layer50_quanto_bf16_int8.safetensors"
with open(path, "rb") as f:
    hdr_len = struct.unpack("<Q", f.read(8))[0]
    print(f"Header length: {hdr_len} bytes")
    header = f.read(hdr_len)
    # Parse as JSON
    import json
    data = json.loads(header)
    keys = sorted(data.keys())
    print(f"Total tensors: {len(keys)}")
    # Print first 50 keys (name + dtype + shape)
    for k in keys[:50]:
        t = data[k]
        dtype = t.get("dtype", "?")
        shape = t.get("shape", [])
        print(f"  {k}: {dtype} {shape}")
    print("...")
    # Show prefixes
    prefixes = set()
    for k in keys:
        parts = k.split(".")
        if len(parts) >= 3:
            prefixes.add(".".join(parts[:3]))
        elif len(parts) >= 2:
            prefixes.add(".".join(parts[:2]))
        else:
            prefixes.add(parts[0])
    print(f"\nKey prefixes (first 3 levels): {sorted(prefixes)[:30]}")
