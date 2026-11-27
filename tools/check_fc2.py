import numpy as np
from safetensors.torch import load_file

sd = load_file("D:/code/Wan2GP/ckpts/MiniMax-H3-Turbo-MERGED.safetensors")

# Check fc2 weight
fc2_key = "blocks.0.mlp.fc2.weight"
fc2_scale_key = "blocks.0.mlp.fc2.weight_scale"

fc2_raw = sd[fc2_key].numpy()  # Should be INT8
fc2_scale = sd[fc2_scale_key].numpy()

print(f"fc2 raw shape: {fc2_raw.shape}, dtype: {fc2_raw.dtype}")
print(f"fc2 scale shape: {fc2_scale.shape}, dtype: {fc2_scale.dtype}")
print(f"fc2 raw range: [{fc2_raw.min()}, {fc2_raw.max()}]")
print(f"fc2 scale range: [{fc2_scale.min():.8f}, {fc2_scale.max():.8f}]")
print(f"fc2 scale mean: {fc2_scale.mean():.8f}")

# Dequantize
fc2_deq = fc2_raw.astype(np.float32) * fc2_scale[None, :]  # [H, FD] * [H] broadcast
print(f"\nfc2 dequantized shape: {fc2_deq.shape}")
print(f"fc2 dequantized range: [{fc2_deq.min():.6f}, {fc2_deq.max():.6f}]")
print(f"fc2 dequantized rms: {np.sqrt(np.mean(fc2_deq**2)):.6f}")
print(f"fc2 dequantized first 10: {fc2_deq[0, :10]}")
