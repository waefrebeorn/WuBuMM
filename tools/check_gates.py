import sys
sys.path.insert(0, "D:/code/Wan2GP")
from safetensors.torch import load_file
import numpy as np

sd = load_file("D:/code/Wan2GP/ckpts/MiniMax-H3-Turbo-MERGED.safetensors")
adaln_w = sd["blocks.0.adaln_proj.linear.weight"].numpy()
adaln_b = sd["blocks.0.adaln_proj.linear.bias"].numpy()
adaln_table = sd["adaln_t_table"].numpy()

emb = adaln_table[1024]
emb_silu = emb / (1 + np.exp(-emb))
params = adaln_w @ emb_silu + adaln_b

gate_msa = params[2*5376:3*5376]
gate_mlp = params[5*5376:6*5376]
print(f"gate_msa: mean={gate_msa.mean():.6f}, std={gate_msa.std():.6f}")
print(f"gate_mlp: mean={gate_mlp.mean():.6f}, std={gate_mlp.std():.6f}")

# Also check scale values
scale_msa = params[5376:2*5376]
scale_mlp = params[4*5376:5*5376]
print(f"\nscale_msa: mean={scale_msa.mean():.6f}")
print(f"scale_mlp: mean={scale_mlp.mean():.6f}")
print(f"(1+scale_msa): mean={(1+scale_msa).mean():.6f}")
print(f"(1+scale_mlp): mean={(1+scale_mlp).mean():.6f}")
