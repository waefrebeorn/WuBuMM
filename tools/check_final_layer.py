import sys; sys.path.insert(0, "D:/code/Wan2GP")
from safetensors.torch import load_file
import numpy as np
sd = load_file("D:/code/Wan2GP/ckpts/MiniMax-H3-Turbo-MERGED.safetensors")
w = sd["final_layer.video_out.weight"]
print(f"final_layer weight shape: {w.shape}, dtype: {w.dtype}")
print(f"final_layer weight range: [{w.min():.6f}, {w.max():.6f}]")
print(f"final_layer weight std: {w.std():.6f}")
b = sd["final_layer.video_out.bias"]
print(f"\nfinal_layer bias shape: {b.shape}")
print(f"final_layer bias range: [{b.min():.6f}, {b.max():.6f}]")
