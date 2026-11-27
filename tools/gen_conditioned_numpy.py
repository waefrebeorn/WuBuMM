#!/usr/bin/env python3
"""Generate conditioned embeddings using Semantic Bridge adapter."""
import struct
import json
import numpy as np

def load_safetensors_single(path, key):
    """Load a single tensor from safetensors."""
    with open(path, 'rb') as f:
        header_len = struct.unpack('<Q', f.read(8))[0]
        header = json.loads(f.read(header_len))
        info = header[key]
        dtype = info['dtype']
        shape = info['shape']
        off0, off1 = info['data_offsets']
        f.seek(8 + header_len + off0)
        raw = f.read(off1 - off0)
    
    if dtype == 'F16':
        return np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape)
    elif dtype == 'F32':
        return np.frombuffer(raw, dtype=np.float32).reshape(shape)
    elif dtype == 'BF16':
        return (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(shape)
    raise ValueError(f"Unknown dtype {dtype}")

def load_safetensors_meta(path):
    """Load all tensors from safetensors with metadata handling."""
    with open(path, 'rb') as f:
        header_len = struct.unpack('<Q', f.read(8))[0]
        header = json.loads(f.read(header_len))
        data = f.read()
    
    tensors = {}
    for key, info in header.items():
        if key == '__metadata__':
            continue
        dtype = info['dtype']
        shape = info['shape']
        off0, off1 = info['data_offsets']
        raw = data[off0:off1]
        if dtype == 'F16':
            arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape)
        elif dtype == 'F32':
            arr = np.frombuffer(raw, dtype=np.float32).reshape(shape)
        elif dtype == 'BF16':
            arr = (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(shape)
        else:
            continue
        tensors[key] = arr
    return tensors

def silu(x):
    """Numerically stable SiLU."""
    x_clipped = np.clip(x, -50, 50)
    return x_clipped / (1.0 + np.exp(-x_clipped))

def main():
    # Load text embeddings
    text_path = r'C:\Users\eman5\WuBuMM\build\qwen3vl_text_embeds_v3.f32'
    with open(text_path, 'rb') as f:
        dims = struct.unpack('ii', f.read(8))
        text_emb = np.frombuffer(f.read(), dtype=np.float32).reshape(dims[0], dims[1])
    print(f"Text embeddings: {text_emb.shape}, range=[{text_emb.min():.4f}, {text_emb.max():.4f}]")
    
    # Load Semantic Bridge
    bridge_path = r'C:\Users\eman5\WuBuMM\build\MiniMaxH3_SemanticBridge_v1.safetensors'
    bridge = load_safetensors_meta(bridge_path)
    print(f"Bridge keys: {list(bridge.keys())}")
    
    # 3-layer MLP: 5120 -> 512 -> 5120
    fc1_w = bridge['fc1.weight']
    fc1_b = bridge['fc1.bias']
    fc2_w = bridge['fc2.weight']
    fc2_b = bridge['fc2.bias']
    fc3_w = bridge['fc3.weight']
    fc3_b = bridge['fc3.bias']
    
    # Forward pass
    x = silu(text_emb @ fc1_w.T + fc1_b)
    x = silu(x @ fc2_w.T + fc2_b)
    x = x @ fc3_w.T + fc3_b
    bridge_out = x
    print(f"Bridge output: range=[{bridge_out.min():.4f}, {bridge_out.max():.4f}]")
    
    # Formula: C = H + alpha * MLP(H)
    alpha = 0.10
    conditioned = text_emb + alpha * bridge_out
    print(f"Conditioned: {conditioned.shape}, range=[{conditioned.min():.4f}, {conditioned.max():.4f}]")
    
    # Load condition_proj from DiT safetensors
    dit_path = r'D:\code\Wan2GP\ckpts\MiniMax-H3-FL2VA-pruned_rank8_int8_convrot.safetensors'
    cond_w = load_safetensors_single(dit_path, 'condition_proj.weight')
    cond_b = load_safetensors_single(dit_path, 'condition_proj.bias')
    print(f"condition_proj: {cond_w.shape}")
    
    # Apply condition_proj: [16, 5120] @ [5120, 5376] + [5376] = [16, 5376]
    conditioned_proj = conditioned @ cond_w.T + cond_b
    print(f"Projected: {conditioned_proj.shape}, range=[{conditioned_proj.min():.4f}, {conditioned_proj.max():.4f}]")
    
    # Save
    output_path = r'C:\Users\eman5\WuBuMM\build\h3_text_conditioned_v3.f32'
    with open(output_path, 'wb') as f:
        f.write(struct.pack('ii', *conditioned_proj.shape))
        f.write(conditioned_proj.astype(np.float32).tobytes())
    print(f"Saved: {output_path}")

if __name__ == '__main__':
    main()
