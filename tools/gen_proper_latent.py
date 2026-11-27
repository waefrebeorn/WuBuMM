"""Generate a proper latent using Wan2GP's pipeline, then decode with our VAE."""
import sys, os
sys.path.insert(0, "D:/code/Wan2GP")
os.chdir("D:/code/Wan2GP")

import numpy as np
import torch

print("Loading Wan2GP pipeline...")
from wan import WanGP

# Initialize pipeline
pipeline = WanGP(
    model_path="D:/code/Wan2GP/ckpts/MiniMax-H3-Turbo-MERGED.safetensors",
    text_encoder_path=None,  # No text for now
    device="cuda" if torch.cuda.is_available() else "cpu",
)

print(f"Pipeline loaded on {pipeline.device}")

# Generate with minimal settings
prompt = ""
negative_prompt = ""
width, height = 448, 256
num_frames = 28
num_steps = 4
cfg_scale = 1.0  # No CFG for unconditional

print(f"Generating {num_frames} frames at {width}x{height}...")
latent = pipeline.generate(
    prompt=prompt,
    negative_prompt=negative_prompt,
    width=width,
    height=height,
    num_frames=num_frames,
    num_inference_steps=num_steps,
    cfg_scale=cfg_scale,
    seed=42,
)

print(f"Generated latent shape: {latent.shape}")
print(f"Latent range: [{latent.min():.4f}, {latent.max():.4f}]")

# Save in VAE input format [3136, 24]
# The latent from the pipeline should be [1, C, T, H, W] or [1, seq, C]
if latent.dim() == 5:
    # [1, C, T, H, W] -> [1, T*H*W, C]
    b, c, t, h, w = latent.shape
    latent_flat = latent.permute(0, 2, 3, 4, 1).reshape(-1, c)
elif latent.dim() == 3:
    # [1, seq, C]
    latent_flat = latent.reshape(-1, latent.shape[-1])
else:
    latent_flat = latent.reshape(-1, latent.shape[-1])

print(f"Flat latent shape: {latent_flat.shape}")

# Save as binary
latent_np = latent_flat.cpu().numpy().astype(np.float32)
with open("C:/Users/eman5/WuBuMM/build/h3_proper_latent.bin", "wb") as f:
    header = np.array([latent_np.shape[0], latent_np.shape[1]], dtype=np.int32)
    f.write(header.tobytes())
    f.write(latent_np.tobytes())

print(f"Saved: h3_proper_latent.bin")
