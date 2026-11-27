import sys, os
os.chdir("D:/code/Wan2GP")
sys.path.insert(0, "D:/code/Wan2GP")

import numpy as np
import torch
from safetensors.torch import load_file

# Load the same latent
with open("C:/Users/eman5/WuBuMM/build/h3_dit_fp32_test.bin","rb") as f:
    dims = np.frombuffer(f.read(8), dtype=np.int32)
    latent = np.frombuffer(f.read(), dtype=np.float32).reshape(dims[0], dims[1])

# Load VAE checkpoint
sd = load_file("D:/code/Wan2GP/ckpts/MiniMax-H3-video_vae_fp16.safetensors")

# Check if post_quant_conv is in the VAE checkpoint
pq_keys = [k for k in sd if 'post_quant' in k or 'quant_conv' in k]
print("post_quant keys:", pq_keys)

# Load the full VAE (with post_quant_conv) using ComfyUI's code
# Actually, let me just compute post_quant_conv manually
pq_w = sd.get("post_quant_conv.weight", None)
pq_b = sd.get("post_quant_conv.bias", None)
if pq_w is not None:
    print(f"post_quant_conv weight shape: {pq_w.shape}")
    print(f"post_quant_conv bias shape: {pq_b.shape}")
    
    # Apply post_quant_conv: z = x @ w^T + b
    # x: [3136, 24], w: [24, 24], b: [24]
    x = torch.from_numpy(latent.copy()).float()
    w = pq_w.float().squeeze(-1).squeeze(-1).squeeze(-1)  # [24, 24]
    b = pq_b.float()  # [24]
    z = x @ w.T + b
    print(f"After post_quant_conv: shape={z.shape}, range=[{z.min():.4f}, {z.max():.4f}]")
    
    # Now decode with the decoder (without post_quant_conv in forward)
    # ... (use the same decoder as check_wan2gp_seams2.py but with z as input)
else:
    print("No post_quant_conv in checkpoint!")
EOF
