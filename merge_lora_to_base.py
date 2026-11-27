#!/usr/bin/env python3
"""
Merge H3 Turbo LoRA into the base INT8 checkpoint.
Handles qkv_proj decomposition/recomposition, FFN mapping, and INT8 re-quantization.
"""
import os
import re
import time
import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

BASE_PATH = "D:/code/Wan2GP/ckpts/MiniMax-H3-FL2VA-pruned_rank8_int8_convrot.safetensors"
LORA_PATH = "D:/code/Wan2GP/ckpts/loras/minimax_h3_lightx2v_fl2v_turbo_4step_alpha128_v1.1_768p_bf16.safetensors"
OUTPUT_PATH = "D:/code/Wan2GP/ckpts/MiniMax-H3-Turbo-MERGED.safetensors"


def load_safetensors(path):
    """Load all tensors from a safetensors file into a dict."""
    tensors = {}
    with safe_open(path, framework="pt", device="cpu") as f:
        for key in f.keys():
            tensors[key] = f.get_tensor(tensors[key] if False else key)  # just get tensor
    # Reload properly
    tensors = {}
    with safe_open(path, framework="pt", device="cpu") as f:
        for key in f.keys():
            tensors[key] = f.get_tensor(key)
    return tensors


def quantize_int8(tensor_fp32):
    """Quantize a float32 tensor to INT8 with per-row scale.
    Returns (int8_tensor, scale_tensor).
    """
    abs_max = torch.max(torch.abs(tensor_fp32), dim=1, keepdim=True)[0]
    scale = abs_max / 127.0
    scale = torch.clamp(scale, min=1e-8)
    int8_tensor = torch.round(tensor_fp32 / scale).to(torch.int8)
    return int8_tensor, scale


def dequantize_int8(int8_tensor, scale):
    """Dequantize INT8 tensor back to float32."""
    return int8_tensor.float() * scale


def apply_lora_to_weight(weight, lora_A, lora_B, alpha, rank):
    """Apply LoRA: W_new = W + (alpha/rank) * B @ A
    lora_A: [rank, in_features]
    lora_B: [out_features, rank]
    weight: [out_features, in_features]
    """
    scale_factor = alpha / rank
    lora_delta = (lora_B.float() @ lora_A.float()) * scale_factor
    return weight.float() + lora_delta


def parse_lora_groups(lora_tensors):
    """Parse LoRA tensors into groups of (A, B, alpha) keyed by prefix."""
    lora_groups = {}
    
    # Pattern: everything before .lora_A.default.weight / .lora_B.default.weight / .alpha
    # The prefix can contain dots: transformer_blocks.0.attn.to_out.0
    #                           or: transformer_blocks.0.ff.net.0.proj
    #                           or: token_refiner.refiner_blocks.0.ff.net.2
    
    for key, tensor in lora_tensors.items():
        # Try to match lora_A
        for suffix in ['.lora_A.default.weight', '.lora_B.default.weight']:
            if key.endswith(suffix):
                prefix = key[:-len(suffix)]
                if prefix not in lora_groups:
                    lora_groups[prefix] = {}
                if 'lora_A' in suffix:
                    lora_groups[prefix]['A'] = tensor
                else:
                    lora_groups[prefix]['B'] = tensor
                break
        else:
            # Try alpha
            if key.endswith('.alpha'):
                prefix = key[:-len('.alpha')]
                if prefix not in lora_groups:
                    lora_groups[prefix] = {}
                lora_groups[prefix]['alpha'] = tensor
    
    return lora_groups


def lora_prefix_to_base_key(prefix):
    """Convert LoRA key prefix to base model key for weight."""
    # transformer_blocks.{i}.attn.to_q -> blocks.{i}.attn.qkv_proj.weight
    m = re.match(r'transformer_blocks\.(\d+)\.attn\.to_[qkv]$', prefix)
    if m:
        return f'blocks.{m.group(1)}.attn.qkv_proj.weight'
    
    m = re.match(r'transformer_blocks\.(\d+)\.attn\.to_out\.0$', prefix)
    if m:
        return f'blocks.{m.group(1)}.attn.out_proj.weight'
    
    m = re.match(r'transformer_blocks\.(\d+)\.ff\.net\.0\.proj$', prefix)
    if m:
        return f'blocks.{m.group(1)}.mlp.fc1.weight'
    
    m = re.match(r'transformer_blocks\.(\d+)\.ff\.net\.2$', prefix)
    if m:
        return f'blocks.{m.group(1)}.mlp.fc2.weight'
    
    # token_refiner.refiner_blocks.{i}.attn.to_q -> token_refiner.blocks.{i}.attn.qkv_proj.weight
    m = re.match(r'token_refiner\.refiner_blocks\.(\d+)\.attn\.to_[qkv]$', prefix)
    if m:
        return f'token_refiner.blocks.{m.group(1)}.attn.qkv_proj.weight'
    
    m = re.match(r'token_refiner\.refiner_blocks\.(\d+)\.attn\.to_out\.0$', prefix)
    if m:
        return f'token_refiner.blocks.{m.group(1)}.attn.out_proj.weight'
    
    m = re.match(r'token_refiner\.refiner_blocks\.(\d+)\.ff\.net\.0\.proj$', prefix)
    if m:
        return f'token_refiner.blocks.{m.group(1)}.mlp.fc1.weight'
    
    m = re.match(r'token_refiner\.refiner_blocks\.(\d+)\.ff\.net\.2$', prefix)
    if m:
        return f'token_refiner.blocks.{m.group(1)}.mlp.fc2.weight'
    
    return None


def get_target_type(prefix):
    """Determine which part of the fused weight this LoRA targets."""
    if '.to_q' in prefix:
        return 'q'
    elif '.to_k' in prefix:
        return 'k'
    elif '.to_v' in prefix:
        return 'v'
    elif '.to_out' in prefix:
        return 'out'
    elif '.net.0.proj' in prefix:
        return 'fc1'
    elif '.net.2' in prefix:
        return 'fc2'
    return 'unknown'


def prefix_to_short(prefix):
    """Shorten prefix for display."""
    m = re.match(r'transformer_blocks\.(\d+\..*)', prefix)
    if m:
        return f"tb.{m.group(1)}"
    m = re.match(r'token_refiner\.refiner_blocks\.(\d+\..*)', prefix)
    if m:
        return f"rr.{m.group(1)}"
    return prefix


def main():
    t0 = time.time()
    print(f"Loading base checkpoint: {BASE_PATH}")
    base_tensors = load_safetensors(BASE_PATH)
    print(f"  Loaded {len(base_tensors)} tensors in {time.time()-t0:.1f}s")
    
    print(f"Loading LoRA checkpoint: {LORA_PATH}")
    lora_tensors = load_safetensors(LORA_PATH)
    print(f"  Loaded {len(lora_tensors)} tensors in {time.time()-t0:.1f}s")
    
    # Parse LoRA groups
    lora_groups = parse_lora_groups(lora_tensors)
    print(f"  Found {len(lora_groups)} LoRA target groups")
    
    # Validate groups
    incomplete = 0
    for prefix, group in lora_groups.items():
        if 'A' not in group or 'B' not in group:
            print(f"  WARNING: {prefix} missing A or B")
            incomplete += 1
        if 'alpha' not in group:
            print(f"  WARNING: {prefix} missing alpha")
            incomplete += 1
    if incomplete == 0:
        print("  All groups have A, B, and alpha")
    
    # Group LoRA targets by base key
    base_to_lora = {}  # base_key -> list of (lora_prefix, target_type)
    
    unmapped = 0
    for prefix in lora_groups:
        base_key = lora_prefix_to_base_key(prefix)
        if base_key is None:
            print(f"  WARNING: Cannot map LoRA prefix '{prefix}'")
            unmapped += 1
            continue
        
        target = get_target_type(prefix)
        if base_key not in base_to_lora:
            base_to_lora[base_key] = []
        base_to_lora[base_key].append((prefix, target))
    
    print(f"  Mapped to {len(base_to_lora)} base keys ({unmapped} unmapped)")
    
    # Show what we're going to process
    qkv_count = sum(1 for k in base_to_lora if 'qkv_proj' in k)
    out_count = sum(1 for k in base_to_lora if 'out_proj' in k)
    fc1_count = sum(1 for k in base_to_lora if 'fc1' in k)
    fc2_count = sum(1 for k in base_to_lora if 'fc2' in k)
    print(f"  Targets: {qkv_count} qkv_proj, {out_count} out_proj, {fc1_count} fc1, {fc2_count} fc2")
    
    # Process each base key
    merged_tensors = dict(base_tensors)  # start with base
    processed_keys = set()
    errors = []
    
    for base_key, lora_list in base_to_lora.items():
        if base_key not in base_tensors:
            errors.append(f"Base key '{base_key}' not found in base checkpoint")
            continue
        
        base_weight = base_tensors[base_key]
        print(f"  Processing {base_key}: shape={tuple(base_weight.shape)}, dtype={base_weight.dtype}")
        
        is_qkv = 'qkv_proj' in base_key
        
        # Dequantize if INT8
        if base_weight.dtype == torch.int8:
            scale_key = base_key + '_scale'
            if scale_key in base_tensors:
                scale = base_tensors[scale_key]
                weight_fp32 = dequantize_int8(base_weight, scale)
            else:
                errors.append(f"No scale found for {base_key} (looked for {scale_key})")
                continue
        elif base_weight.dtype == torch.bfloat16:
            weight_fp32 = base_weight.float()
        else:
            weight_fp32 = base_weight.float()
        
        if is_qkv:
            # Decompose qkv_proj [3*single_dim, in_features] into Q, K, V
            total_dim = weight_fp32.shape[0]
            if total_dim % 3 != 0:
                errors.append(f"qkv_proj dim {total_dim} not divisible by 3 for {base_key}")
                continue
            single_dim = total_dim // 3
            
            Q = weight_fp32[0:single_dim, :].clone()
            K = weight_fp32[single_dim:2*single_dim, :].clone()
            V = weight_fp32[2*single_dim:3*single_dim, :].clone()
            
            # Apply LoRA to each
            for lora_prefix, target in lora_list:
                group = lora_groups[lora_prefix]
                lora_A = group['A']
                lora_B = group['B']
                alpha = float(group.get('alpha', torch.tensor(128.0)).flatten()[0])
                rank = lora_A.shape[0]
                
                print(f"    LoRA {prefix_to_short(lora_prefix)} -> {target} (α={alpha}, r={rank})")
                
                if target == 'q':
                    Q = apply_lora_to_weight(Q, lora_A, lora_B, alpha, rank)
                elif target == 'k':
                    K = apply_lora_to_weight(K, lora_A, lora_B, alpha, rank)
                elif target == 'v':
                    V = apply_lora_to_weight(V, lora_A, lora_B, alpha, rank)
            
            # Re-merge
            qkv_new = torch.cat([Q, K, V], dim=0)
            
            # Re-quantize to INT8 (since base was INT8)
            if base_tensors[base_key].dtype == torch.int8:
                qkv_int8, qkv_scale = quantize_int8(qkv_new)
                merged_tensors[base_key] = qkv_int8
                scale_key = base_key + '_scale'
                merged_tensors[scale_key] = qkv_scale
                print(f"    Re-quantized to INT8, scale shape: {tuple(qkv_scale.shape)}")
            else:
                # Refiner blocks are BF16 - keep as BF16
                merged_tensors[base_key] = qkv_new.bfloat16()
                print(f"    Kept as BF16 (refiner block)")
            
            processed_keys.add(base_key)
            
        else:
            # Non-qkv: out_proj, fc1, fc2
            lora_prefix, target = lora_list[0]  # should be only one
            group = lora_groups[lora_prefix]
            lora_A = group['A']
            lora_B = group['B']
            alpha = float(group.get('alpha', torch.tensor(128.0)).flatten()[0])
            rank = lora_A.shape[0]
            
            print(f"    LoRA {prefix_to_short(lora_prefix)} -> {target} (α={alpha}, r={rank})")
            
            weight_new = apply_lora_to_weight(weight_fp32, lora_A, lora_B, alpha, rank)
            
            # Re-quantize if base was INT8
            if base_tensors[base_key].dtype == torch.int8:
                weight_int8, weight_scale = quantize_int8(weight_new)
                merged_tensors[base_key] = weight_int8
                scale_key = base_key + '_scale'
                merged_tensors[scale_key] = weight_scale
                print(f"    Re-quantized to INT8, scale shape: {tuple(weight_scale.shape)}")
            else:
                # BF16 (refiner blocks)
                merged_tensors[base_key] = weight_new.bfloat16()
                print(f"    Kept as BF16 (refiner block)")
            
            processed_keys.add(base_key)
    
    # Report errors
    if errors:
        print(f"\nERRORS ({len(errors)}):")
        for e in errors:
            print(f"  {e}")
    
    # Save merged checkpoint
    print(f"\nSaving merged checkpoint to: {OUTPUT_PATH}")
    save_file(merged_tensors, OUTPUT_PATH)
    
    file_size = os.path.getsize(OUTPUT_PATH)
    file_size_mb = file_size / (1024**2)
    file_size_gb = file_size / (1024**3)
    
    elapsed = time.time() - t0
    print(f"\n{'='*60}")
    print(f"SUCCESS: Merged checkpoint saved!")
    print(f"  Output: {OUTPUT_PATH}")
    print(f"  File size: {file_size_mb:.1f} MB ({file_size_gb:.2f} GB)")
    print(f"  Total tensors: {len(merged_tensors)}")
    print(f"  Modified keys: {len(processed_keys)}")
    print(f"  Time elapsed: {elapsed:.1f}s")
    print(f"{'='*60}")
    
    # Print summary of modified keys
    print(f"\nModified keys ({len(processed_keys)}):")
    for k in sorted(processed_keys):
        t = merged_tensors[k]
        print(f"  {k}: shape={tuple(t.shape)}, dtype={t.dtype}")


if __name__ == "__main__":
    main()
