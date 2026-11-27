import sys
sys.path.insert(0, "D:/code/Wan2GP")
from safetensors.torch import load_file

sd = load_file("D:/code/Wan2GP/ckpts/MiniMax-H3-Turbo-MERGED.safetensors")

# Check if scale1/scale2 exist
for bl in [0, 1]:
    for name in ["scale1", "scale2", "gate1", "gate2"]:
        key = f"blocks.{bl}.{name}"
        if key in sd:
            print(f"{key}: {sd[key].shape} range=[{sd[key].min():.6f}, {sd[key].max():.6f}]")
        else:
            print(f"{key}: NOT FOUND")

# Check adaln_proj structure
adaln_w = sd["blocks.0.adaln_proj.linear.weight"].numpy()
adaln_b = sd["blocks.0.adaln_proj.linear.bias"].numpy()
print(f"\nadaln_proj.linear.weight: {adaln_w.shape}")
print(f"adaln_proj.linear.bias: {adaln_b.shape}")
print(f"96768 / 5376 = {96768/5376}")
print(f"96768 / 18 = {96768/18}")

# The 18 groups are likely:
# For 3 modalities (video, audio, text) x 6 params each = 18
# Video: shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp
# But wait - maybe it's NOT per-modality. Maybe it's:
# shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp for EACH of 3 contexts

# Let me check: does the ComfyUI code for THIS model use adaln?
# Look at the key structure
all_keys = sorted(sd.keys())
print(f"\nAll keys with 'blocks.0':")
for k in all_keys:
    if k.startswith("blocks.0."):
        print(f"  {k}")
