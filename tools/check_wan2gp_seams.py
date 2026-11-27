import numpy as np
import sys
sys.path.insert(0, "D:/code/Wan2GP")
import torch
from safetensors.torch import load_file

# Load the same latent that our DiT produced
with open("build/h3_dit_fp32_test.bin","rb") as f:
    dims = np.frombuffer(f.read(8), dtype=np.int32)
    latent = np.frombuffer(f.read(), dtype=np.float32).reshape(dims[0], dims[1])

print(f"Latent shape: {latent.shape}, range: [{latent.min():.4f}, {latent.max():.4f}]")

# Load VAE
sd = load_file("D:/code/Wan2GP/ckpts/MiniMax-H3-video_vae_fp16.safetensors")

from models.minimax_h3.components.video_autoencoder import MiniMaxH3VideoViTDecoder3d

decoder = MiniMaxH3VideoViTDecoder3d(
    patch_size=16, patch_size_t=4, in_channels=24, out_channels=3,
    num_layers=36, heads=32, dim_head=64, rope_theta=100.0,
    rope_dim_ratio=0.75, bias=True, eps=1e-5, num_register_tokens=4,
)

state_dict = {}
for k, v in sd.items():
    if k.startswith("decoder."):
        state_dict[k[len("decoder."):]] = v

decoder.load_state_dict(state_dict, strict=False)
decoder.eval()

# Prepare input [B, C, T, H, W]
latent_t = torch.from_numpy(latent.copy()).reshape(1, 7, 16, 28, 24).permute(0, 4, 1, 2, 3).float()
print(f"Input tensor: {latent_t.shape}")

with torch.no_grad():
    output = decoder(latent_t)

print(f"Output shape: {output.shape}")
out_np = output.numpy()[0]  # [C, T*pt, H*ph, W*pw]

# Convert to [T, H, W, C, pt, ph, pw] for comparison
C, Tpt, Hph, Wpw = out_np.shape  # [3, 28, 256, 448]
T,pt,H,ph,W,pw = 7,4,16,16,28,16
patches = out_np.reshape(C, T, pt, H, ph, W, pw).permute(1, 3, 5, 0, 2, 4, 6)
print(f"Patches shape: {patches.shape}")

# Check seams
seams_h = []
for t in range(T):
    for h in range(H):
        for w in range(W-1):
            edge_r = patches[t,h,w,:,:,:,pw-1]
            edge_l = patches[t,h,w+1,:,:,:,0]
            seams_h.append(np.abs(edge_r - edge_l).mean())

seams_v = []
for t in range(T):
    for h in range(H-1):
        for w in range(W):
            edge_b = patches[t,h,w,:,:,ph-1,:]
            edge_t = patches[t,h+1,w,:,:,0,:]
            seams_v.append(np.abs(edge_b - edge_t).mean())

interior = []
for t in range(2):
    for h in range(H):
        for w in range(W):
            patch = patches[t,h,w]
            for c in range(C):
                interior.append(np.abs(patch[c,:,:,:-1] - patch[c,:,:,1:]).mean())
                interior.append(np.abs(patch[c,:,:-1,:] - patch[c,:,1:,:]).mean())

print(f"Wan2GP VAE seams H: {np.mean(seams_h):.4f}")
print(f"Wan2GP VAE seams V: {np.mean(seams_v):.4f}")
print(f"Wan2GP interior: {np.mean(interior):.4f}")
if np.mean(interior) > 0:
    print(f"Wan2GP ratio H: {np.mean(seams_h)/np.mean(interior):.2f}x")
    print(f"Wan2GP ratio V: {np.mean(seams_v)/np.mean(interior):.2f}x")
