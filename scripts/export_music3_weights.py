#!/usr/bin/env python3
"""
export_music3_weights.py — Export MiniMax Music3 safetensors → raw binary files
for the WuBuMM C11 engine with CORRECT naming conventions.

Usage:
  unset PYTHONPATH
  .venv_wubumm/Scripts/python.exe export_music3_weights.py \
    --src D:/1aivoice/WuBuMM/models/MiniMax-Music3 \
    --dst E:/WuBuMM/build
"""
import argparse, os, sys, json, numpy as np

def find_safetensors(src, subdir=None):
    """Find safetensors files, handling sharded models."""
    base = os.path.join(src, subdir) if subdir else src
    # Check for sharded index
    index_file = os.path.join(base, "model.safetensors.index.json")
    if os.path.exists(index_file):
        with open(index_file) as f:
            idx = json.load(f)
        files = sorted(set(idx["weight_map"].values()))
        return [os.path.join(base, f) for f in files]
    # Check for diffusion_pytorch_model index
    index_file = os.path.join(base, "diffusion_pytorch_model.safetensors.index.json")
    if os.path.exists(index_file):
        with open(index_file) as f:
            idx = json.load(f)
        files = sorted(set(idx["weight_map"].values()))
        return [os.path.join(base, f) for f in files]
    # Single file
    for name in ["model.safetensors", "diffusion_pytorch_model.safetensors"]:
        direct = os.path.join(base, name)
        if os.path.exists(direct):
            return [direct]
    return []

def load_tensor(st_files, key):
    """Load a tensor from safetensors files, converting to float32 numpy."""
    from safetensors import safe_open
    for f in st_files:
        with safe_open(f, framework="pt") as sf:
            if key in sf.keys():
                t = sf.get_tensor(key)
                return t.float().numpy()
    return None

def export_llm(src, dst):
    """Export Qwen3-8B LLM weights as BF16 .bin files."""
    print("=== Exporting LLM (Qwen3-8B) ===")
    os.makedirs(dst, exist_ok=True)
    
    st_files = find_safetensors(src, "language_model")
    if not st_files:
        print(f"  WARNING: no LLM safetensors found")
        return False
    
    print(f"  Loading from: {os.path.basename(st_files[0])} ({len(st_files)} shards)")
    
    HIDDEN, LAYERS = 4096, 36
    Q_HEADS, KV_HEADS, HEAD_DIM = 32, 8, 128
    FFN = 12288
    
    # Mapping: C11 name → HF key
    for l in range(LAYERS):
        prefix = f"model.layers.{l}"
        maps = {
            f"model_layers_{l}_self_attn_q_proj_weight.bin": f"{prefix}.self_attn.q_proj.weight",
            f"model_layers_{l}_self_attn_k_proj_weight.bin": f"{prefix}.self_attn.k_proj.weight",
            f"model_layers_{l}_self_attn_v_proj_weight.bin": f"{prefix}.self_attn.v_proj.weight",
            f"model_layers_{l}_self_attn_o_proj_weight.bin": f"{prefix}.self_attn.o_proj.weight",
            f"model_layers_{l}_mlp_gate_proj_weight.bin": f"{prefix}.mlp.gate_proj.weight",
            f"model_layers_{l}_mlp_up_proj_weight.bin": f"{prefix}.mlp.up_proj.weight",
            f"model_layers_{l}_mlp_down_proj_weight.bin": f"{prefix}.mlp.down_proj.weight",
            f"model_layers_{l}_input_layernorm_weight.bin": f"{prefix}.input_layernorm.weight",
            f"model_layers_{l}_post_attention_layernorm_weight.bin": f"{prefix}.post_attention_layernorm.weight",
        }
        for out_name, key in maps.items():
            t = load_tensor(st_files, key)
            if t is None:
                print(f"  MISSING: {key}")
                continue
            # fp32 → bf16 (truncate top 16 bits)
            t_bf16 = (t.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
            t_bf16.tofile(os.path.join(dst, out_name))
        if l % 6 == 0:
            print(f"  Layer {l}/36 done")
    
    # Embedding, norm, lm_head
    embed_maps = {
        "model_tokens_embed_weight.bin": "model.embed_tokens.weight",
        "model_norm_weight.bin": "model.norm.weight",
        "lm_head_weight.bin": "lm_head.weight",
    }
    for out_name, key in embed_maps.items():
        t = load_tensor(st_files, key)
        if t is not None:
            t_bf16 = (t.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
            t_bf16.tofile(os.path.join(dst, out_name))
    
    print(f"  LLM export complete → {dst}")
    return True

def export_flow_transformer(src, dst):
    """Export flow-matching transformer (2.4B) with C11 naming convention."""
    print("=== Exporting Flow Transformer (2.4B) ===")
    os.makedirs(dst, exist_ok=True)
    
    st_files = find_safetensors(src, "transformer")
    if not st_files:
        print(f"  WARNING: no flow transformer safetensors found")
        return False
    
    print(f"  Loading from: {os.path.basename(st_files[0])} ({len(st_files)} shards)")
    
    LAYERS = 36
    D, FF = 2048, 8192
    
    # Export structural weights
    struct_maps = {
        "preprocess_conv.bin": ("preprocess_conv.weight", None),
        "proj_in.bin": ("proj_in.weight", None),
        "time_proj.bin": ("time_proj.weight", None),
        "time_w1.bin": ("time_embed.linear_1.weight", None),
        "time_b1.bin": ("time_embed.linear_1.bias", None),
        "time_w2.bin": ("time_embed.linear_2.weight", None),
        "time_b2.bin": ("time_embed.linear_2.bias", None),
        "proj_out.bin": ("proj_out.weight", None),
        "postprocess_conv.bin": ("postprocess_conv.weight", None),
    }
    
    for out_name, (key, _) in struct_maps.items():
        t = load_tensor(st_files, key)
        if t is not None:
            # F32 for structural weights
            t.astype(np.float32).tofile(os.path.join(dst, out_name))
    
    # Export per-block weights
    for l in range(LAYERS):
        block_maps = {
            f"blk_{l}_to_q.bin": f"transformer_blocks.{l}.attn.to_q.weight",
            f"blk_{l}_to_k.bin": f"transformer_blocks.{l}.attn.to_k.weight",
            f"blk_{l}_to_v.bin": f"transformer_blocks.{l}.attn.to_v.weight",
            f"blk_{l}_to_out_0.bin": f"transformer_blocks.{l}.attn.to_out.0.weight",
            f"blk_{l}_ff_in_w.bin": f"transformer_blocks.{l}.ff_in.weight",
            f"blk_{l}_ff_in_b.bin": f"transformer_blocks.{l}.ff_in.bias",
            f"blk_{l}_ff_out_w.bin": f"transformer_blocks.{l}.ff_out.weight",
            f"blk_{l}_ff_out_b.bin": f"transformer_blocks.{l}.ff_out.bias",
            f"blk_{l}_norm1_w.bin": f"transformer_blocks.{l}.norm1.weight",
            f"blk_{l}_norm1_b.bin": f"transformer_blocks.{l}.norm1.bias",
            f"blk_{l}_norm2_w.bin": f"transformer_blocks.{l}.norm2.weight",
            f"blk_{l}_norm2_b.bin": f"transformer_blocks.{l}.norm2.bias",
        }
        for out_name, key in block_maps.items():
            t = load_tensor(st_files, key)
            if t is None:
                print(f"  MISSING: {key}")
                continue
            # F32 (flow loader converts to BF16 internally)
            t.astype(np.float32).tofile(os.path.join(dst, out_name))
        if l % 6 == 0:
            print(f"  Block {l}/36 done")
    
    print(f"  Flow transformer export complete → {dst}")
    return True

def export_vocoder(src, dst):
    """Export Flow-VAE vocoder (123M) weights."""
    print("=== Exporting Vocoder (Flow-VAE 123M) ===")
    os.makedirs(dst, exist_ok=True)
    
    st_files = find_safetensors(src, "vocoder")
    if not st_files:
        print(f"  WARNING: no vocoder safetensors found")
        return False
    
    print(f"  Loading from: {st_files[0]}")
    
    # Export all tensors as F32 .bin with vocoder naming convention
    # The vocoder loader expects names like "dec_in_proj_weight.bin", etc.
    # Map from HF names to C11 vocoder names
    name_map = {
        "dec_in_proj.weight": "dec_in_proj_weight.bin",
        "dec_in_proj.bias": "dec_in_proj_bias.bin",
        "conv_in.weight": "conv_in_weight.bin",
        "conv_in.bias": "conv_in_bias.bin",
        "conv_out.weight": "conv_out_weight.bin",
        "conv_out.bias": "conv_out_bias.bin",
        "snake_out.alpha": "snake_out_alpha.bin",
    }
    
    from safetensors import safe_open
    count = 0
    for f in st_files:
        with safe_open(f, framework="pt") as sf:
            for key in sf.keys():
                t = sf.get_tensor(key).float().numpy()
                # Map name or use default
                out_name = name_map.get(key, key.replace(".", "_") + ".bin")
                # Handle block-specific naming: blocks.X.res.Y.snake1.alpha → blocks_X_res_unitY_snake1_alpha.bin
                if key.startswith("blocks."):
                    # Parse: blocks.{s}.res.{r}.{rest}
                    parts = key.split(".")
                    if len(parts) >= 4:
                        s = parts[1]
                        if parts[2] == "res":
                            r = parts[3]
                            rest = "_".join(parts[4:])
                            out_name = f"blocks_{s}_res_unit{r}_{rest}.bin"
                        elif parts[2] == "conv_t1":
                            rest = "_".join(parts[3:])
                            out_name = f"blocks_{s}_conv_t1_{rest}.bin"
                        else:
                            out_name = key.replace(".", "_") + ".bin"
                
                t.astype(np.float32).tofile(os.path.join(dst, out_name))
                count += 1
    
    print(f"  Vocoder: {count} tensors exported → {dst}")
    return True

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", default="D:/1aivoice/WuBuMM/models/MiniMax-Music3")
    parser.add_argument("--dst", default="E:/WuBuMM/build")
    args = parser.parse_args()
    
    print(f"Source: {args.src}")
    print(f"Dest:   {args.dst}")
    print()
    
    r1 = export_llm(args.src, os.path.join(args.dst, "llm_weights"))
    print()
    r2 = export_flow_transformer(args.src, os.path.join(args.dst, "transformer_weights"))
    print()
    r3 = export_vocoder(args.src, os.path.join(args.dst, "vocoder_weights"))
    
    print("\n=== SUMMARY ===")
    print(f"  LLM:       {'OK' if r1 else 'SKIPPED'}")
    print(f"  Flow:      {'OK' if r2 else 'SKIPPED'}")
    print(f"  Vocoder:   {'OK' if r3 else 'SKIPPED'}")

if __name__ == "__main__":
    main()
