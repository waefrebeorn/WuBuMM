import sys
sys.path.insert(0, "D:/code/Wan2GP")
from safetensors.torch import load_file

sd = load_file("D:/code/Wan2GP/ckpts/MiniMax-H3-Turbo-MERGED.safetensors")

# Check QKV weight shape
w = sd["blocks.0.attn.qkv_proj.weight"]
print(f"qkv_proj.weight: {w.shape}")  # Should be [3*inner, hidden]

# Check attention params
print(f"\nSearching for attention config keys...")
for k in sorted(sd.keys()):
    if "config" in k.lower() or "num_attention" in k.lower() or "head" in k.lower():
        print(f"  {k}: {sd[k].shape if hasattr(sd[k], 'shape') else sd[k]}")

# Check shapes of key weights
for key in ["blocks.0.attn.qkv_proj.weight", "blocks.0.attn.out_proj.weight",
            "blocks.0.norm1.weight", "blocks.0.norm2.weight"]:
    if key in sd:
        print(f"{key}: {sd[key].shape}")
