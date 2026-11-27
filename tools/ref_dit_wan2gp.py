#!/usr/bin/env python3
"""Use Wan2GP's actual MiniMaxH3Transformer to generate DiT output."""
import sys, os
sys.path.insert(0, "D:/code/Wan2GP")
os.chdir("D:/code/Wan2GP")

import numpy as np
import torch
from safetensors.torch import load_file

print("=== Using Wan2GP's actual transformer ===")

# Load checkpoint
sd = load_file("D:/code/Wan2GP/ckpts/MiniMax-H3-Turbo-MERGED.safetensors")

# Import the actual transformer class
from models.minimax_h3.transformer import MiniMaxH3Transformer, DiTBlock, Attention, MLP, AdalnProj, TimeEmbedder, RotaryEmbedding

# Model config (from Wan2GP)
config = {
    "hidden_size": 5376,
    "num_attention_heads": 56,
    "attention_head_dim": 128,
    "ffn_hidden_size": 14336,
    "time_embed_dim": 8,
    "norm_eps": 1e-5,
    "qk_norm_eps": 1e-5,
    "final_norm_eps": 1e-5,
    "num_layers": 50,
    "patch_size": (1, 2, 2),
    "rope_inv_freq_len": 16,
    "rope_theta": 10000.0,
}

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16

print(f"Creating transformer ({device}, {dtype})...")

# Create transformer
transformer = MiniMaxH3Transformer(
    hidden_size=config["hidden_size"],
    num_attention_heads=config["num_attention_heads"],
    attention_head_dim=config["attention_head_dim"],
    ffn_hidden_size=config["ffn_hidden_size"],
    time_embed_dim=config["time_embed_dim"],
    num_layers=config["num_layers"],
    patch_size=config["patch_size"],
    rope_inv_freq_len=config["rope_inv_freq_len"],
    rope_theta=config["rope_theta"],
    norm_eps=config["norm_eps"],
    qk_norm_eps=config["qk_norm_eps"],
    final_norm_eps=config["final_norm_eps"],
    dtype=dtype,
    device=device,
)

# Load weights
# Map checkpoint keys to model keys
state_dict = {}
for k, v in sd.items():
    # The checkpoint uses blocks.N.* format
    state_dict[k] = v

# Try loading
missing, unexpected = transformer.load_state_dict(state_dict, strict=False)
print(f"Missing keys: {len(missing)}")
print(f"Unexpected keys: {len(unexpected)}")
if missing:
    print(f"First 5 missing: {missing[:5]}")
if unexpected:
    print(f"First 5 unexpected: {unexpected[:5]}")

transformer.eval()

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

# Apply video_patch_proj
W_pp = sd["video_patch_proj.weight"].to(dtype).to(device)
b_pp = sd["video_patch_proj.bias"].to(dtype).to(device)
x = torch.from_numpy(patches_np).to(dtype).to(device) @ W_pp.T + b_pp
x = x.unsqueeze(0)  # [1, 784, 5376]

print(f"After patch_proj: shape={x.shape}, range=[{x.min().item():.4f}, {x.max().item():.4f}]")

# Generate position IDs and RoPE
# For video-only: all tokens are video with the same timestep
# Position IDs for 3D RoPE: [t, h, w] for each token
position_ids = []
pidx = 0
for t in range(7):
    for h in range(0, 16, 2):
        for w in range(0, 28, 2):
            # For each token in the patch, use the center position
            position_ids.append([t, h, w])
            pidx += 1
position_ids = torch.tensor(position_ids, dtype=torch.long, device=device)  # [784, 3]

# Create RoPE
rope_model = RotaryEmbedding(freq_dim=config["rope_inv_freq_len"], theta=config["rope_theta"], device=device)
rope = rope_model(position_ids, device)  # [1, 784, 16]

print(f"RoPE shape: {rope.shape}")

# Actually, looking at the Wan2GP code, the RoPE is more complex.
# Let me skip RoPE for now and see if the model runs.

# Denoising steps
def compute_sigmas(steps, shift=12.0):
    sigmas = []
    for i in range(steps + 1):
        base = 1.0 - i / steps
        sigma = shift * base / (1 + (shift - 1) * base)
        sigmas.append(sigma)
    return sigmas

sigmas = compute_sigmas(4, shift=12.0)
print(f"Sigmas: {sigmas}")

adaln_table = sd["adaln_t_table"].to(dtype).to(device)

# Initial noise
patches = torch.from_numpy(patches_np).to(dtype).to(device).unsqueeze(0)  # [1, 784, 96]

num_steps = 4
for step in range(num_steps):
    sigma = sigmas[step]
    sigma_next = sigmas[step + 1]
    print(f"\n=== Step {step+1}/{num_steps} (sigma={sigma:.4f} -> {sigma_next:.4f}) ===")
    
    # Re-project patches
    x = patches.to(dtype).to(device) @ W_pp.T + b_pp
    x = x.unsqueeze(0) if x.dim() == 2 else x
    
    # Time embedding
    t_idx = int((1.0 - sigma) * 1024)
    t_idx = min(t_idx, 1024)
    emb = F.silu(adaln_table[t_idx])
    
    # Run transformer
    with torch.no_grad():
        # The transformer expects x as a list
        velocity = transformer([x], emb, rope=rope)
    
    print(f"Velocity: shape={velocity.shape}, range=[{velocity.min().item():.4f}, {velocity.max().item():.4f}]")
    
    # Euler step
    step_size = sigma - sigma_next
    patches = patches + velocity * step_size
    
    print(f"Patches: range=[{patches.min().item():.4f}, {patches.max().item():.4f}]")

# Save final patches
patches_np = patches.squeeze(0).cpu().float().numpy()
print(f"\nFinal patches: shape={patches_np.shape}, range=[{patches_np.min():.4f}, {patches_np.max():.4f}]")

# Save
with open("C:/Users/eman5/WuBuMM/build/h3_ref_dit_output.bin", "wb") as f:
    header = np.array([patches_np.shape[0], patches_np.shape[1]], dtype=np.int32)
    f.write(header.tobytes())
    f.write(patches_np.tobytes())

print(f"Saved: h3_ref_dit_output.bin")
