import numpy as np
from safetensors.torch import load_file

sd = load_file("D:/code/Wan2GP/ckpts/MiniMax-H3-Turbo-MERGED.safetensors")

# Check the comfy_quant tensor
cq = sd["blocks.0.attn.qkv_proj.comfy_quant"]
print(f"comfy_quant dtype: {cq.dtype}")
print(f"comfy_quant shape: {cq.shape}")
print(f"comfy_quant first 10: {cq.flatten()[:10]}")

# Compare with the standard weight
w = sd["blocks.0.attn.qkv_proj.weight"]
print(f"\nweight dtype: {w.dtype}")
print(f"weight shape: {w.shape}")

# The comfy_quant might be the actual dequantized weight
# Let me check if comfy_quant matches the dequantized INT8 weight
qkv_scale = sd["blocks.0.attn.qkv_proj.weight_scale"].float().numpy()
w_deq = w.float().numpy() * qkv_scale

print(f"\nDequantized INT8 first 10: {w_deq.flatten()[:10]}")
print(f"comfy_quant first 10: {cq.flatten()[:10]}")
print(f"Match: {np.allclose(w_deq.flatten()[:10], cq.flatten()[:10])}")
