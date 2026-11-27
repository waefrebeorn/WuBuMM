#!/usr/bin/env python3
"""Generate video using PyTorch DiT in BF16 (matching Wan2GP's default)."""
import sys, os
import numpy as np

os.chdir("D:/code/Wan2GP")
sys.path.insert(0, "D:/code/Wan2GP")

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

print("=== Reference: PyTorch DiT (BF16) ===")
print(f"CUDA available: {torch.cuda.is_available()}")
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")

# Load checkpoint
sd = load_file("D:/code/Wan2GP/ckpts/MiniMax-H3-Turbo-MERGED.safetensors")

# Model dims
H = 5376
INNER = 7168
HEADS = 56
HDIM = 128
FD = 14336
VIDEO_CH = 96

# Use BF16 (matching Wan2GP default)
dtype = torch.bfloat16

# Generate input noise
np.random.seed(42)
latent = np.random.randn(7, 16, 28, 24).astype(np.float32)

# Extract patches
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

adaln_table = sd["adaln_t_table"].to(dtype).to(device)

# Denoising loop
patches = torch.from_numpy(patches_np).to(dtype).to(device).unsqueeze(0)  # [1, 784, 96]

num_steps = 4
for step in range(num_steps):
    sigma = sigmas[step]
    sigma_next = sigmas[step + 1]
    print(f"\n=== Step {step+1}/{num_steps} (sigma={sigma:.4f} -> {sigma_next:.4f}) ===")
    
    # Re-project patches to hidden space
    x = patches.to(dtype).to(device) @ W_pp.T + b_pp
    x = x.unsqueeze(0) if x.dim() == 2 else x
    
    # Time embedding
    t_idx = int((1.0 - sigma) * 1024)
    t_idx = min(t_idx, 1024)
    emb = F.silu(adaln_table[t_idx])
    
    # Run 50 DiT blocks
    for bl in range(50):
        norm1_w = sd[f"blocks.{bl}.norm1.weight"].to(dtype).to(device)
        norm2_w = sd[f"blocks.{bl}.norm2.weight"].to(dtype).to(device)
        qkv_w = sd[f"blocks.{bl}.attn.qkv_proj.weight"].to(dtype).to(device)
        out_w = sd[f"blocks.{bl}.attn.out_proj.weight"].to(dtype).to(device)
        q_norm_w = sd[f"blocks.{bl}.attn.q_norm.weight"].to(dtype).to(device)
        k_norm_w = sd[f"blocks.{bl}.attn.k_norm.weight"].to(dtype).to(device)
        fc1_w = sd[f"blocks.{bl}.mlp.fc1.weight"].to(dtype).to(device)
        fc2_w = sd[f"blocks.{bl}.mlp.fc2.weight"].to(dtype).to(device)
        adaln_w = sd[f"blocks.{bl}.adaln_proj.linear.weight"].to(dtype).to(device)
        adaln_b = sd[f"blocks.{bl}.adaln_proj.linear.bias"].to(dtype).to(device)
        
        # AdaLN
        adaln = adaln_w @ emb + adaln_b
        adaln = adaln.reshape(18, H)
        shift_msa, scale_msa, gate_msa = adaln[0], adaln[1], adaln[2]
        shift_mlp, scale_mlp, gate_mlp = adaln[3], adaln[4], adaln[5]
        
        # Attention branch
        h = F.rms_norm(x, [H], weight=norm1_w, eps=1e-6)
        h = h * (1.0 + scale_msa.unsqueeze(0)) + shift_msa.unsqueeze(0)
        qkv = h @ qkv_w.T
        qkv = qkv.reshape(1, 784, HEADS, 3 * HDIM)
        q = qkv[:, :, :, :HDIM]
        k = qkv[:, :, :, HDIM:2*HDIM]
        v = qkv[:, :, :, 2*HDIM:3*HDIM]
        q = F.rms_norm(q, [HDIM], weight=q_norm_w, eps=1e-6)
        k = F.rms_norm(k, [HDIM], weight=k_norm_w, eps=1e-6)
        scale_attn = 1.0 / np.sqrt(HDIM)
        attn_scores = torch.einsum('bqhd,bkhd->bqhk', q, k) * scale_attn
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_out = torch.einsum('bqhk,bkhd->bqhd', attn_weights, v)
        attn_out = attn_out.reshape(1, 784, -1)
        out = attn_out @ out_w.T
        x = x + gate_msa.unsqueeze(0) * out
        
        # MLP branch
        h = F.rms_norm(x, [H], weight=norm2_w, eps=1e-6)
        h = h * (1.0 + scale_mlp.unsqueeze(0)) + shift_mlp.unsqueeze(0)
        fc1 = h @ fc1_w.T
        gate_val, up = fc1.chunk(2, dim=-1)
        ff = F.silu(gate_val) * up
        out2 = ff @ fc2_w.T
        x = x + gate_mlp.unsqueeze(0) * out2
        
        if bl == 0 or bl == 24 or bl == 49:
            print(f"  Block {bl+1}: range=[{x.min().item():.4f}, {x.max().item():.4f}]")
    
    # Final layer
    final_norm_w = sd["final_layer.norm"].to(dtype).to(device)
    final_w = sd["final_layer.video_out.weight"].to(dtype).to(device)
    final_b = sd["final_layer.video_out.bias"].to(dtype).to(device)
    adaln_final_w = sd["final_layer.adaln_proj.linear.weight"].to(dtype).to(device)
    adaln_final_b = sd["final_layer.adaln_proj.linear.bias"].to(dtype).to(device)
    
    h = F.rms_norm(x, [H], weight=final_norm_w, eps=1e-6)
    adaln_final = adaln_final_w @ emb + adaln_final_b
    shift_final, scale_final = adaln_final[0], adaln_final[1]
    h = h * (1.0 + scale_final.unsqueeze(0)) + shift_final.unsqueeze(0)
    velocity = h @ final_w.T + final_b
    
    # Euler step
    step_size = sigma - sigma_next
    patches = patches + velocity * step_size
    
    print(f"  Velocity: range=[{velocity.min().item():.4f}, {velocity.max().item():.4f}]")
    print(f"  Patches: range=[{patches.min().item():.4f}, {patches.max().item():.4f}]")

# Save final patches for VAE decode
patches_np = patches.squeeze(0).cpu().float().numpy()
print(f"\nFinal patches: shape={patches_np.shape}, range=[{patches_np.min():.4f}, {patches_np.max():.4f}]")

# Save as VAE input [3136, 24]
# Unpatchify: [784, 96] -> [3136, 24]
T, H, W = 7, 16, 28
vae_input = np.zeros((T * H * W, 24), dtype=np.float32)
pidx = 0
for t in range(T):
    for h in range(0, H, 2):
        for w in range(0, W, 2):
            for dh in range(2):
                for dw in range(2):
                    spatial_idx = (h + dh) * W + (w + dw)
                    full_token = t * (H * W) + spatial_idx
                    for c in range(24):
                        vae_input[full_token, c] = patches_np[pidx, c * 4 + dh * 2 + dw]
            pidx += 1

print(f"VAE input: shape={vae_input.shape}, range=[{vae_input.min():.4f}, {vae_input.max():.4f}]")

# Save
with open("C:/Users/eman5/WuBuMM/build/h3_proper_latent.bin", "wb") as f:
    header = np.array([vae_input.shape[0], vae_input.shape[1]], dtype=np.int32)
    f.write(header.tobytes())
    f.write(vae_input.tobytes())

print(f"Saved: h3_proper_latent.bin")
