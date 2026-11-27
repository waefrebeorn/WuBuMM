import numpy as np

# === Wan2GP RoPE (from source code) ===
# MiniMaxH3VideoRotaryPosEmbed.__init__:
#   dim = int(64 * 0.75) = 48
#   theta = 100.0
#   num_axes = 3
#   inv_freq = 1.0 / theta ** arange(0, 1, 2*num_axes/dim)
#   step = 2*3/48 = 0.125

rope_dim = 48
theta = 100.0
num_axes = 3
step = 2 * num_axes / rope_dim
inv_freq_wan2gp = 1.0 / (theta ** np.arange(0, 1, step))
print(f"Wan2GP inv_freq: {inv_freq_wan2gp}")

# My C code inv_freq:
# inv_freq[i] = 1.0 / powf(100.0, (2.0 * i) / 16.0) for i in 0..7
inv_freq_c = np.array([1.0 / (100.0 ** (2.0 * i / 16.0)) for i in range(8)])
print(f"C code inv_freq: {inv_freq_c}")

print(f"inv_freq match: {np.allclose(inv_freq_wan2gp, inv_freq_c)}")

# === Position IDs ===
t, h, w = 7, 16, 28
# Wan2GP: grids = [2.0 * (arange(0.5, s) / s) - 1.0 for s in (t, h, w)]
grids = [2.0 * (np.arange(0.5, s) / s) - 1.0 for s in (t, h, w)]
pos_ids = np.stack(np.meshgrid(*grids, indexing="ij"), axis=-1).reshape(-1, 3)
print(f"\nPosition IDs shape: {pos_ids.shape}")
print(f"First position: {pos_ids[0]}")

# Wan2GP: angles = 2*pi * pos_ids[:,:,:,None] * inv_freq[None,None,None,:]
# pos_ids: [1, 3136, 3] -> [1, 3136, 3, 1]
# inv_freq: [1, 1, 1, 8]
# Result: [1, 3136, 3, 8]
pos_ids_batch = pos_ids.reshape(1, -1, 3, 1)  # [1, 3136, 3, 1]
inv_freq_reshaped = inv_freq_wan2gp.reshape(1, 1, 1, -1)  # [1, 1, 1, 8]
angles_wan2gp = 2.0 * np.pi * pos_ids_batch * inv_freq_reshaped  # [1, 3136, 3, 8]
# Wan2GP: angles.flatten(2, 3) -> [1, 3136, 24]
angles_flat = angles_wan2gp.reshape(1, 3136, 24)
# Wan2GP: angles.tile(2) -> [1, 3136, 48]
angles_tiled = np.tile(angles_flat, (1, 1, 2))
cos_wan2gp = np.cos(angles_tiled[0, 0])  # First token
sin_wan2gp = np.sin(angles_tiled[0, 0])

# === My C code RoPE ===
# C code computes per-patch:
# t_coords[i] = 2.0 * (i + 0.5) / latent_t - 1.0
# Same for h, w
# Then for each patch: angles[f] = 2*pi * pos[0] * inv_freq[f] for f in 0..7 (t)
#                    angles[8+f] = 2*pi * pos[1] * inv_freq[f] for f in 0..7 (h)
#                    angles[16+f] = 2*pi * pos[2] * inv_freq[f] for f in 0..7 (w)
#                    angles[24+f] = angles[f] (tile)

t_coords = [2.0 * (i + 0.5) / 7 - 1.0 for i in range(7)]
h_coords = [2.0 * (i + 0.5) / 16 - 1.0 for i in range(16)]
w_coords = [2.0 * (i + 0.5) / 28 - 1.0 for i in range(28)]

# First patch: ti=0, hi=0, wi=0
pos = [t_coords[0], h_coords[0], w_coords[0]]
print(f"C code first position: {pos}")
print(f"Wan2GP first position: {pos_ids[0]}")

angles_c = np.zeros(48)
for f in range(8):
    angles_c[f] = 2.0 * np.pi * pos[0] * inv_freq_c[f]
for f in range(8):
    angles_c[8+f] = 2.0 * np.pi * pos[1] * inv_freq_c[f]
for f in range(8):
    angles_c[16+f] = 2.0 * np.pi * pos[2] * inv_freq_c[f]
for f in range(24):
    angles_c[24+f] = angles_c[f]

cos_c = np.cos(angles_c)
sin_c = np.sin(angles_c)

print(f"\nWan2GP cos[0,:10]: {cos_wan2gp[:10]}")
print(f"C code cos[0,:10]: {cos_c[:10]}")
print(f"Max diff in cos: {np.max(np.abs(cos_wan2gp - cos_c)):.10f}")
print(f"Max diff in sin: {np.max(np.abs(sin_wan2gp - sin_c)):.10f}")

if np.allclose(cos_wan2gp, cos_c, atol=1e-5) and np.allclose(sin_wan2gp, sin_c, atol=1e-5):
    print("\nRoPE MATCHES! The cos/sin computation is identical.")
else:
    print("\nRoPE DOES NOT MATCH!")
