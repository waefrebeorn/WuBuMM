#!/usr/bin/env python3
"""Generate conditioned embeddings using Semantic Bridge adapter."""
import numpy as np
from safetensors.torch import safe_open
import torch
import torch.nn as nn
import struct

class SemanticBridge(nn.Module):
    def __init__(self):
        super().__init__()
        # 3-layer MLP: 5120 -> 512 -> 5120
        self.fc1 = nn.Linear(5120, 512, bias=True)
        self.fc2 = nn.Linear(512, 512, bias=True)
        self.fc3 = nn.Linear(512, 5120, bias=True)
    
    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = self.fc3(x)
        return x

def main():
    # Load text embeddings
    text_path = r'C:\Users\eman5\WuBuMM\build\qwen3vl_text_embeds_v3.f32'
    with open(text_path, 'rb') as f:
        dims = struct.unpack('ii', f.read(8))
        text_emb = np.frombuffer(f.read(), dtype=np.float32).reshape(dims[0], dims[1])
    print(f"Text embeddings: {text_emb.shape}")
    
    # Load Semantic Bridge
    bridge_path = r'C:\Users\eman5\WuBuMM\build\MiniMaxH3_SemanticBridge_v1.safetensors'
    bridge = SemanticBridge()
    with safe_open(bridge_path, framework='pt') as f:
        sd = {k: f.get_tensor(k) for k in f.keys()}
        print(f"Bridge keys: {list(sd.keys())}")
        bridge.load_state_dict({k.replace('adapter.', ''): v for k, v in sd.items()}, strict=False)
    bridge.eval()
    
    # Generate bridge output
    alpha = 0.10
    with torch.no_grad():
        text_tensor = torch.tensor(text_emb, dtype=torch.float32)
        bridge_out = bridge(text_tensor)
        # Formula: C = H + alpha * MLP(H)
        conditioned = text_tensor + alpha * bridge_out
    
    cond_np = conditioned.numpy()
    print(f"Conditioned: {cond_np.shape}, range=[{cond_np.min():.4f}, {cond_np.max():.4f}]")
    
    # Project from 5120 to 5376 (condition_proj)
    # The condition_proj is a Linear(5120, 5376, bias=True) in the DiT
    # We need to load it from the safetensors
    dit_path = r'D:\code\Wan2GP\ckpts\MiniMax-H3-FL2VA-pruned_rank8_int8_convrot.safetensors'
    with safe_open(dit_path, framework='pt') as f:
        cond_w = f.get_tensor('condition_proj.weight').float()
        cond_b = f.get_tensor('condition_proj.bias').float()
        print(f"condition_proj: {cond_w.shape}")
    
    # Apply condition_proj
    conditioned_proj = conditioned @ cond_w.T + cond_b
    cond_proj_np = conditioned_proj.numpy()
    print(f"Projected: {cond_proj_np.shape}, range=[{cond_proj_np.min():.4f}, {cond_proj_np.max():.4f}]")
    
    # Save
    output_path = r'C:\Users\eman5\WuBuMM\build\h3_text_conditioned_v3.f32'
    with open(output_path, 'wb') as f:
        f.write(struct.pack('ii', *cond_proj_np.shape))
        f.write(cond_proj_np.astype(np.float32).tobytes())
    print(f"Saved: {output_path}")

if __name__ == '__main__':
    main()
