#!/usr/bin/env python3
"""Encode text prompt using Wan2GP's pipeline text encoder.
This uses the exact same code path as the real pipeline.
"""
import sys
import os
import numpy as np

def main():
    prompt = sys.argv[1] if len(sys.argv) > 1 else "A beautiful sunset over the ocean with waves crashing on the shore"
    output_path = sys.argv[2] if len(sys.argv) > 2 else "build/text_embeds.bin"
    
    print(f"Prompt: {prompt}")
    
    sys.path.insert(0, "D:/code/Wan2GP")
    import torch
    
    # Load the text encoder config
    from models.minimax_h3.text_encoder import MiniMaxH3TextEncoder, load_h3_qwen_config
    
    config_path = "D:/code/Wan2GP/ckpts/Qwen3-VL-32B-Instruct/config.json"
    config = load_h3_qwen_config(config_path)
    print(f"Text hidden size: {config.text_config.hidden_size}")
    
    # Create model
    model = MiniMaxH3TextEncoder(config)
    
    # Load weights from safetensors
    from safetensors.torch import load_file
    sd = load_file("D:/code/Wan2GP/ckpts/Qwen3-VL-32B-Instruct/Qwen3-VL-32B-Instruct-layer50_quanto_bf16_int8.safetensors")
    
    # The text encoder weights are under various prefixes
    # Let's just load what we can
    model_dict = model.state_dict()
    compatible_sd = {}
    for k, v in sd.items():
        # Try various prefix removals
        for prefix in ["language_model.", "model.", ""]:
            if prefix and k.startswith(prefix):
                new_k = k[len(prefix):]
                if new_k in model_dict:
                    compatible_sd[new_k] = v
                    break
    
    missing, unexpected = model.load_state_dict(compatible_sd, strict=False)
    print(f"Loaded {len(compatible_sd)} weights, {len(missing)} missing")
    
    model.eval()
    model.to("cpu")
    
    # Tokenize
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("D:/code/Wan2GP/ckpts/Qwen3-VL-32B-Instruct")
    inputs = tokenizer(prompt, return_tensors="pt", max_length=512, truncation=True)
    print(f"Tokens: {inputs['input_ids'].shape[1]} tokens")
    
    # Encode
    with torch.no_grad():
        text_states = model(**inputs)
    
    print(f"Text states type: {type(text_states)}")
    if isinstance(text_states, (list, tuple)):
        text_states = text_states[0]
    print(f"Text states shape: {text_states.shape}")
    
    # The raw text embedding (before condition_proj)
    # Shape: [1, seq_len, 5120]
    text_np = text_states.float().numpy()
    print(f"Text embedding shape: {text_np.shape}")
    print(f"Text embedding range: [{text_np.min():.6f}, {text_np.max():.6f}]")
    
    # Save raw text states
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    text_np.tofile(output_path)
    print(f"Saved raw text states to: {output_path}")
    
    # Also save just the first token (CLS) as a single vector
    cls_embed = text_np[0, 0, :]  # [5120]
    cls_path = output_path.replace('.bin', '_cls.bin')
    cls_embed.tofile(cls_path)
    print(f"Saved CLS embedding to: {cls_path}")
    
    # Save mean pooling
    mean_embed = text_np[0].mean(axis=0)  # [5120]
    mean_path = output_path.replace('.bin', '_mean.bin')
    mean_embed.tofile(mean_path)
    print(f"Saved mean embedding to: {mean_path}")

if __name__ == "__main__":
    main()
