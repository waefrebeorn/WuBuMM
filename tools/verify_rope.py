import torch
import numpy as np
import struct
import sys
sys.path.insert(0, 'D:/code/Wan2GP')

# Import Wan2GP's RoPE
from models.minimax_h3.components.video_autoencoder import MiniMaxH3VideoRotaryPosEmbed

# Create RoPE module (same params as VAE)
rope = MiniMaxH3VideoRotaryPosEmbed(48, theta=100.0)

# Create position IDs (same as VAE)
t, h, w = 7, 16, 28
grids = [2.0 * (torch.arange(0.5, s) / s) - 1.0 for s in (t, h, w)]
pos_ids = torch.stack(torch.meshgrid(*grids, indexing="ij"), dim=-1).reshape(-1, 3)
pos_ids = pos_ids.unsqueeze(0)  # [1, 3136, 3]

# Add suffix for register+cls tokens
suffix = torch.zeros((1, 5, 3))
pos_ids = torch.cat([pos_ids, suffix], dim=1)  # [1, 3141, 3]

# Compute RoPE
cos_wan2gp, sin_wan2gp = rope(pos_ids)
print(f"Wan2GP cos shape: {cos_wan2gp.shape}")
print(f"Wan2GP sin shape: {sin_wan2gp.shape}")

# Now compute with my C code's algorithm
# inv_freq = 1/100^(i/8) for i=0..7
inv_freq = [1.0 / (100.0 ** (i/8.0)) for i in range(8)]
print(f"inv_freq: {inv_freq}")

# Compute angles for first token (position 0,0,0)
pos = [2.0 * 0.5 / 7 - 1.0, 2.0 * 0.5 / 16 - 1.0, 2.0 * 0.5 / 28 - 1.0]
print(f"Position [0]: {pos}")

angles = []
for f in range(8):
    angles.append(2.0 * np.pi * pos[0] * inv_freq[f])  # t
for f in range(8):
    angles.append(2.0 * np.pi * pos[1] * inv_freq[f])  # h
for f in range(8):
    angles.append(2.0 * np.pi * pos[2] * inv_freq[f])  # w
angles_tile = angles + angles  # tile

cos_c = np.cos(angles_tile)
sin_c = np.sin(angles_tile)

# Compare with Wan2GP
cos_w = cos_wan2gp[0, 0, 0, :].numpy()  # First token, first head
sin_w = sin_wan2gp[0, 0, 0, :].numpy()

print(f"\nWan2GP cos[0,:10]: {cos_w[:10]}")
print(f"C code cos[0,:10]: {cos_c[:10]}")
print(f"Max diff in cos: {np.max(np.abs(cos_w - cos_c)):.10f}")
print(f"Max diff in sin: {np.max(np.abs(sin_w - sin_c)):.10f}")

# Check if they match
if np.allclose(cos_w, cos_c, atol=1e-5):
    print("\nRoPE cos MATCHES! ✓")
else:
    print("\nRoPE cos DOES NOT MATCH! ✗")
    # Find where they diverge
    diff = np.abs(cos_w - cos_c)
    worst = np.argmax(diff)
    print(f"Worst at dim {worst}: Wan2GP={cos_w[worst]:.8f}, C={cos_c[worst]:.8f}")
