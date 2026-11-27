#!/usr/bin/env python3
"""Encode text using Wan2GP's text encoder (transformers-based, CPU)."""
import sys
import os
import numpy as np

def main():
    prompt = sys.argv[1] if len(sys.argv) > 1 else "A beautiful sunset over the ocean"
    output_path = sys.argv[2] if len(sys.argv) > 2 else "build/text_embeds_raw.bin"
    
    sys.path.insert(0, "D:/code/Wan2GP")
    import torch
    
    # Load the text encoder directly
    from models.minimax_h3.text_encoder import MiniMaxH3TextEncoder, load_h3_qwen_config
    
    config_path = "D:/code/Wan2GP/ckpts/Qwen3-VL-32B-Instruct/config.json"
    config = load_h3_qwen_config(config_path)
    print(f"Text hidden size: {config.text_config.hidden_size}")
    print(f"Num layers: {config.text_config.num_hidden_layers}")
    
    # Create model
    model = MiniMaxH3TextEncoder(config)
    
    # Load weights from safetensors
    from safetensors.torch import load_file
    sd = load_file("D:/code/Wan2GP/ckpts/Qwen3-VL-32B-Instruct/Qwen3-VL-32B-Instruct-layer50_quanto_bf16_int8.safetensors")
    
    # Load compatible weights
    model_dict = model.state_dict()
    compatible_sd = {}
    for k, v in sd.items():
        # The text encoder uses the language model part
        for prefix in ["language_model.", "model.", ""]:
            if prefix and k.startswith(prefix):
                new_k = k[len(prefix):]
                if new_k in model_dict and model_dict[new_k].shape == v.shape:
                    compatible_sd[new_k] = v
                    break
    
    missing, unexpected = model.load_state_dict(compatible_sd, strict=False)
    print(f"Loaded {len(compatible_sd)} weights, {len(missing)} missing, {len(unexpected)} unexpected")
    if missing:
        print(f"  First 5 missing: {missing[:5]}")
    
    model.eval()
    model.to("cpu")
    
    # Encode
    print(f"Encoding: {prompt}")
    with torch.no_grad():
        text_states = model.encode(prompt, None, "cpu", torch.float32)
    
    print(f"Text states type: {type(text_states)}")
    if isinstance(text_states, (list, tuple)):
        text_states = text_states[0]
    print(f"Text states shape: {text_states.shape}")
    print(f"Text states dtype: {text_states.dtype}")
    
    # Convert to float32 numpy
    text_np = text_states.float().numpy()
    print(f"Range: [{text_np.min():.6f}, {text_np.max():.6f}]")
    
    # Save
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    text_np.tofile(output_path)
    print(f"Saved to: {output_path} ({text_np.size} floats)")
    
    # Save metadata
    with open(output_path.replace('.bin', '_meta.txt'), 'w') as f:
        f.write(f"shape={'x'.join(str(s) for s in text_np.shape)}\n")
        f.write(f"dtype=float32\n")
    print(f"Shape: {text_np.shape}")

if __name__ == "__main__":
    main()
