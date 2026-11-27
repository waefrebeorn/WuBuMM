#!/usr/bin/env python3
"""Run DiT using direct imports, bypassing Wan2GP's import chain."""
import sys, os
import numpy as np

os.chdir("D:/code/Wan2GP")
sys.path.insert(0, "D:/code/Wan2GP")

# Patch the problematic import
import types
import transformers
# Create a dummy masking_utils module
if not hasattr(transformers, 'masking_utils'):
    masking_utils = types.ModuleType('transformers.masking_utils')
    def create_causal_mask(*args, **kwargs):
        return None
    masking_utils.create_causal_mask = create_causal_mask
    sys.modules['transformers.masking_utils'] = masking_utils
    transformers.masking_utils = masking_utils

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

print("=== Direct DiT Reference ===")

# Load checkpoint
sd = load_file("D:/code/Wan2GP/ckpts/MiniMax-H3-Turbo-MERGED.safetensors")

# Import transformer components directly
from models.minimax_h3.transformer import DiTBlock, Attention, MLP, AdalnProj, FinalLayer

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16
H = 5376
HEADS = 56
HDIM = 128
INNER = HEADS * HDIM  # 7168
FD = 14336

print(f"Device: {device}, dtype: {dtype}")

# Build 50 DiT blocks manually
blocks = []
for bl in range(50):
    block = DiTBlock(
        hidden=H,
        heads=HEADS,
        head_dim=HDIM,
        ffn=FD,
        time_dim=8,
        eps=1e-5,
        qk_eps=1e-5,
        dtype=dtype,
        device=device,
    )
    # Load weights for this block
    state_dict = {}
    prefix = f"blocks.{bl}."
    for k, v in sd.items():
        if k.startswith(prefix):
            state_dict[k[len(prefix):]] = v.to(dtype).to(device)
    block.load_state_dict(state_dict, strict=False)
    block.eval()
    blocks.append(block)
    if bl == 0:
        print(f"Block {bl}: loaded {len(state_dict)} keys")

# Build final layer
final_layer = FinalLayer(
    hidden=H,
    time_dim=8,
    video_dim=96,  # VIDEO_CH
    audio_dim=0,  # No audio
    eps=1e-5,
    dtype=dtype,
    device=device,
)
final_state = {}
for k, v in sd.items():
    if k.startswith("final_layer."):
        final_state[k[len("final_layer."):]] = v.to(dtype).to(device)
final_layer.load_state_dict(final_state, strict=False)
final_layer.eval()
print(f"Final layer: loaded {len(final_state)} keys")

# Generate input
np.random.seed(42)
latent = np.random.randn(7, 16, 28, 24).astype(np.float32)
patches_list = []
for t in range(7):
    for h in range(0, 16, 2):
        for w in range(0, 28, 2):
            patch = latent[t, h:h+2, w:w+2, :].flatten()
            patches_list.append(patch)
patches_np = np.stack(patches_list)

# video_patch_proj
W_pp = sd["video_patch_proj.weight"].to(dtype).to(device)
b_pp = sd["video_patch_proj.bias"].to(dtype).to(device)

# Time embedding table
adaln_table = sd["adaln_t_table"].to(dtype).to(device)

# Sigmas
def compute_sigmas(steps, shift=12.0):
    sigmas = []
    for i in range(steps + 1):
        base = 1.0 - i / steps
        sigma = shift * base / (1 + (shift - 1) * base)
        sigmas.append(sigma)
    return sigmas

sigmas = compute_sigmas(4, shift=12.0)
print(f"Sigmas: {sigmas}")

# Initial patches
patches = torch.from_numpy(patches_np).to(dtype).to(device).unsqueeze(0)  # [1, 784, 96]

# Simple position IDs (all zeros for now - no RoPE)
# The Wan2GP uses 3D RoPE but for verification we can skip it

num_steps = 4
for step in range(num_steps):
    sigma = sigmas[step]
    sigma_next = sigmas[step + 1]
    print(f"\n=== Step {step+1}/{num_steps} (sigma={sigma:.4f}) ===")
    
    # Re-project patches
    x = patches.to(dtype).to(device) @ W_pp.T + b_pp
    x = x.unsqueeze(0) if x.dim() == 2 else x
    
    # Time embedding
    t_idx = int((1.0 - sigma) * 1024)
    t_idx = min(t_idx, 1024)
    emb = F.silu(adaln_table[t_idx])
    
    # Run 50 blocks
    for bl, block in enumerate(blocks):
        with torch.no_grad():
            # The block expects x as a list and temb as a tensor
            # It also needs segments and rope
            # For video-only: all tokens are segment 0
            segments = [(0, 784, 0)]  # (start, stop, row)
            x = [x]  # wrap in list
            x = block(x, emb, segments, rope=None)
            x = x[0]  # unwrap from list
        
        if bl == 0 or bl == 24 or bl == 49:
            print(f"  Block {bl+1}: range=[{x.min().item():.4f}, {x.max().item():.4f}]")
    
    # Final layer
    with torch.no_grad():
        video_velocity, _ = final_layer([x], emb, video_segment=(0, 784, 0), audio_segment=(0, 0, 0))
    
    print(f"  Velocity: range=[{video_velocity.min().item():.4f}, {video_velocity.max().item():.4f}]")
    
    # Euler step
    step_size = sigma - sigma_next
    patches = patches + video_velocity * step_size
    print(f"  Patches: range=[{patches.min().item():.4f}, {patches.max().item():.4f}]")

# Save
patches_np = patches.squeeze(0).cpu().float().numpy()
print(f"\nFinal: shape={patches_np.shape}, range=[{patches_np.min():.4f}, {patches_np.max():.4f}]")

with open("C:/Users/eman5/WuBuMM/build/h3_ref_dit_output.bin", "wb") as f:
    header = np.array([patches_np.shape[0], patches_np.shape[1]], dtype=np.int32)
    f.write(header.tobytes())
    f.write(patches_np.tobytes())

print("Saved: h3_ref_dit_output.bin")
