
import struct, numpy as np
import safetensors.torch
import torch

# Load C output
with open('build/post_quant_c.bin', 'rb') as f:
    dims = struct.unpack('ii', f.read(8))
    c_pq = np.frombuffer(f.read(), dtype=np.float32).reshape(dims[0], dims[1])

# Load torch reference
torch_pq = np.fromfile('build/post_quant_torch.bin', dtype=np.float32).reshape(3136, 24)

print(f"C post_quant: shape={c_pq.shape}, range=[{c_pq.min():.6f}, {c_pq.max():.6f}]")
print(f"Torch post_quant: shape={torch_pq.shape}, range=[{torch_pq.min():.6f}, {torch_pq.max():.6f}]")

a = c_pq.astype(np.float64).ravel()
b = torch_pq.astype(np.float64).ravel()
cos = float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-12))
print(f"Cosine similarity: {cos:.10f}")
print(f"Max abs diff: {np.max(np.abs(c_pq - torch_pq)):.8f}")
