#!/usr/bin/env python3
"""
h3_load_weights.py — Load Kijai/pruned H3 safetensors → WuBuMM C11 format.

Converts:
  - qkv_proj (fused Q/K/V) → separate to_q, to_k, to_v
  - comfy_quant int8 → F32 (or NF4) via weight_scale
  - out_proj → to_out
  - fc1/fc2 → ff1/ff2
  - adaln_proj → adaln_w/adaln_b
  - mlp.gate → ffg

Usage:
  python tools/h3_load_weights.py \
    --input models/Kijai-H3/minimax_h3_fastvideo_vsa_datafree_1300step_4step_int8_convrot.safetensors \
    --output build/h3_weights/ \
    --format f32
"""
import argparse
import json
import os
import struct
import numpy as np

def load_safetensors(path):
    """Memory-map a safetensors file, return dict of name -> numpy array (lazy)."""
    import mmap
    with open(path, 'rb') as f:
        header_len = struct.unpack('<Q', f.read(8))[0]
        header = json.loads(f.read(header_len))
        # mmap the rest
        data_offset = 8 + header_len
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    
    tensors = {}
    for name, info in header.items():
        if name == '__metadata__':
            continue
        dtype_map = {
            'F32': np.float32, 'F16': np.float16, 'BF16': np.uint16,
            'I8': np.int8, 'I32': np.int32, 'I64': np.int64,
        }
        dtype_str = info.get('dtype', 'F32')
        dtype = dtype_map.get(dtype_str, np.float32)
        shape = tuple(info['shape'])
        offsets = info['data_offsets']
        arr = np.ndarray(shape, dtype=dtype, buffer=mm, offset=data_offset + offsets[0])
        tensors[name] = arr
    return tensors

def dequant_comfy_quant(weight, weight_scale):
    """Dequantize comfy_quant int8 to float32."""
    # weight: int8 [M, K], weight_scale: [M, num_groups]
    # Each group of K//num_groups columns shares a scale
    if weight_scale is None:
        return weight.astype(np.float32)
    
    M, K = weight.shape
    if weight_scale.ndim == 1:
        # Per-row scale
        return weight.astype(np.float32) * weight_scale[:, None].astype(np.float32)
    else:
        # Per-group scale
        num_groups = weight_scale.shape[1]
        group_size = K // num_groups
        out = np.zeros_like(weight, dtype=np.float32)
        for g in range(num_groups):
            start = g * group_size
            end = start + group_size
            out[:, start:end] = weight[:, start:end].astype(np.float32) * weight_scale[:, g:g+1].astype(np.float32)
        return out

def split_qkv(qkv_weight, hidden, heads, head_dim):
    """Split fused qkv_proj [3*inner, hidden] into separate Q, K, V."""
    inner = heads * head_dim
    assert qkv_weight.shape == (3 * inner, hidden), f"QKV shape mismatch: {qkv_weight.shape} vs expected ({3*inner}, {hidden})"
    q = qkv_weight[0:inner, :]
    k = qkv_weight[inner:2*inner, :]
    v = qkv_weight[2*inner:3*inner, :]
    return q, k, v

def convert_block(tensors, block_idx, hidden, heads, head_dim, ffn_dim, te_dim):
    """Convert one H3 block from safetensors format to WuBuMM format."""
    prefix = f"blocks.{block_idx}.attn"
    mlp_prefix = f"blocks.{block_idx}.mlp"
    ada_prefix = f"blocks.{block_idx}.adaln_proj.linear"
    
    IH = heads * head_dim
    
    # QKV projection: split fused
    qkv_key = f"{prefix}.qkv_proj"
    qkv_w = None
    if f"{qkv_key}.weight" in tensors:
        qkv_w = tensors[f"{qkv_key}.weight"].astype(np.float32)
        # Dequant if needed
        if f"{qkv_key}.weight_scale" in tensors:
            qkv_w = dequant_comfy_quant(tensors[f"{qkv_key}.weight"], tensors[f"{qkv_key}.weight_scale"])
        # Also check for input_scale (comfy quant specific)
        if f"{qkv_key}.input_scale" in tensors:
            pass  # input_scale is for activation, not weight
    elif f"{qkv_key}.comfy_quant" in tensors:
        # Already dequantized
        qkv_w = tensors[f"{qkv_key}.comfy_quant"].astype(np.float32)
    
    if qkv_w is None:
        print(f"  WARNING: No QKV weights for block {block_idx}")
        return None
    
    to_q, to_k, to_v = split_qkv(qkv_w, hidden, heads, head_dim)
    
    # Output projection
    out_w = tensors.get(f"{prefix}.out_proj.weight")
    if out_w is not None:
        out_w = out_w.astype(np.float32)
        if f"{prefix}.out_proj.weight_scale" in tensors:
            out_w = dequant_comfy_quant(tensors[f"{prefix}.out_proj.weight"], tensors[f"{prefix}.out_proj.weight_scale"])
    else:
        out_w = np.zeros((hidden, IH), dtype=np.float32)
    
    # FFN
    ff1_w = tensors.get(f"{mlp_prefix}.fc1.weight")
    if ff1_w is not None:
        ff1_w = ff1_w.astype(np.float32)
        if f"{mlp_prefix}.fc1.weight_scale" in tensors:
            ff1_w = dequant_comfy_quant(tensors[f"{mlp_prefix}.fc1.weight"], tensors[f"{mlp_prefix}.fc1.weight_scale"])
    else:
        ff1_w = np.zeros((ffn_dim, hidden), dtype=np.float32)
    
    ff2_w = tensors.get(f"{mlp_prefix}.fc2.weight")
    if ff2_w is not None:
        ff2_w = ff2_w.astype(np.float32)
        if f"{mlp_prefix}.fc2.weight_scale" in tensors:
            ff2_w = dequant_comfy_quant(tensors[f"{mlp_prefix}.fc2.weight"], tensors[f"{mlp_prefix}.fc2.weight_scale"])
    else:
        ff2_w = np.zeros((hidden, ffn_dim), dtype=np.float32)
    
    # Gate (SwiGLU)
    ffg_w = tensors.get(f"{mlp_prefix}.gate.weight")
    if ffg_w is not None:
        ffg_w = ffg_w.astype(np.float32)
        if f"{mlp_prefix}.gate.weight_scale" in tensors:
            ffg_w = dequant_comfy_quant(tensors[f"{mlp_prefix}.gate.weight"], tensors[f"{mlp_prefix}.gate.weight_scale"])
    else:
        ffg_w = np.zeros((ffn_dim, hidden), dtype=np.float32)
    
    # AdaLN
    ada_w = tensors.get(f"{ada_prefix}.weight")
    ada_b = tensors.get(f"{ada_prefix}.bias")
    if ada_w is not None:
        ada_w = ada_w.astype(np.float32)
        ada_b = ada_b.astype(np.float32) if ada_b is not None else np.zeros(ada_w.shape[0], dtype=np.float32)
    else:
        ada_w = np.zeros((6 * 3 * hidden, te_dim), dtype=np.float32)
        ada_b = np.zeros(6 * 3 * hidden, dtype=np.float32)
    
    # Norms
    nq_w = tensors.get(f"{prefix}.q_norm.weight", np.ones(head_dim, dtype=np.float32)).astype(np.float32)
    nk_w = tensors.get(f"{prefix}.k_norm.weight", np.ones(head_dim, dtype=np.float32)).astype(np.float32)
    n1w = tensors.get(f"blocks.{block_idx}.norm1.weight", np.ones(hidden, dtype=np.float32)).astype(np.float32)
    n2w = tensors.get(f"blocks.{block_idx}.norm2.weight", np.ones(hidden, dtype=np.float32)).astype(np.float32)
    
    return {
        'to_q': to_q, 'to_k': to_k, 'to_v': to_v,
        'to_out': out_w,
        'nq_w': nq_w, 'nk_w': nk_w,
        'ff1': ff1_w, 'ff2': ff2_w, 'ffg': ffg_w,
        'adaln_w': ada_w, 'adaln_b': ada_b,
        'norm1_w': n1w, 'norm2_w': n2w,
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True, help='Input safetensors file')
    parser.add_argument('--output', required=True, help='Output directory')

    parser.add_argument('--num-layers', type=int, default=50)
    parser.add_argument('--hidden', type=int, default=5376)
    parser.add_argument('--heads', type=int, default=56)
    parser.add_argument('--head-dim', type=int, default=128)
    parser.add_argument('--ffn', type=int, default=14336)
    parser.add_argument('--te-dim', type=int, default=2688)
    args = parser.parse_args()
    
    os.makedirs(args.output, exist_ok=True)
    
    print(f"Loading {args.input}...")
    tensors = load_safetensors(args.input)
    print(f"  Loaded {len(tensors)} tensors")
    
    # Convert each block
    for bl in range(args.num_layers):
        block_weights = convert_block(tensors, bl, args.hidden, args.heads, args.head_dim, args.ffn, args.te_dim)
        if block_weights is None:
            print(f"  Skipping block {bl} (not found)")
            continue
        
        # Save each weight as raw binary
        for name, arr in block_weights.items():
            out_path = os.path.join(args.output, f"block_{bl}_{name}.bin")
            if args.format == 'f32':
                arr.astype(np.float32).tofile(out_path)
            elif args.format == 'f16':
                arr.astype(np.float16).tofile(out_path)
        
        if bl % 10 == 0:
            print(f"  Block {bl}/{args.num_layers} converted")
    
    # Save non-block weights (projections, norms, etc.)
    # proj_in (video_patch_proj)
    if 'video_patch_proj.weight' in tensors:
        tensors['video_patch_proj.weight'].astype(np.float32).tofile(
            os.path.join(args.output, 'proj_in_w.bin'))
        if 'video_patch_proj.bias' in tensors:
            tensors['video_patch_proj.bias'].astype(np.float32).tofile(
                os.path.join(args.output, 'proj_in_b.bin'))
    
    # proj_out (final_layer.video_out)
    if 'final_layer.video_out.weight' in tensors:
        tensors['final_layer.video_out.weight'].astype(np.float32).tofile(
            os.path.join(args.output, 'proj_out_w.bin'))
        if 'final_layer.video_out.bias' in tensors:
            tensors['final_layer.video_out.bias'].astype(np.float32).tofile(
                os.path.join(args.output, 'proj_out_b.bin'))
    
    # time_embedder
    if 'time_embedder.linear_1.weight' in tensors:
        tensors['time_embedder.linear_1.weight'].astype(np.float32).tofile(
            os.path.join(args.output, 'time_w1.bin'))
        if 'time_embedder.linear_1.bias' in tensors:
            tensors['time_embedder.linear_1.bias'].astype(np.float32).tofile(
                os.path.join(args.output, 'time_b1.bin'))
        tensors['time_embedder.linear_2.weight'].astype(np.float32).tofile(
            os.path.join(args.output, 'time_w2.bin'))
        if 'time_embedder.linear_2.bias' in tensors:
            tensors['time_embedder.linear_2.bias'].astype(np.float32).tofile(
                os.path.join(args.output, 'time_b2.bin'))
    
    # Save metadata
    meta = {
        'num_layers': args.num_layers,
        'hidden': args.hidden,
        'heads': args.heads,
        'head_dim': args.head_dim,
        'ffn': args.ffn,
        'te_dim': args.te_dim,
        'format': args.format,
        'source': args.input,
    }
    with open(os.path.join(args.output, 'metadata.json'), 'w') as f:
        json.dump(meta, f, indent=2)
    
    print(f"\nDone! Weights saved to {args.output}")
    print(f"Total blocks: {args.num_layers}")

if __name__ == '__main__':
    main()
