#!/usr/bin/env python3
"""Encode a text prompt using MiniMax-H3's text encoder (Qwen3-VL based).
Saves the raw text embedding for use in the C11 DiT pipeline.
"""
import sys
import os
import numpy as np

def main():
    prompt = sys.argv[1] if len(sys.argv) > 1 else "A beautiful sunset over the ocean with waves crashing on the shore"
    output_path = sys.argv[2] if len(sys.argv) > 2 else "build/text_embedding.bin"
    
    print(f"Prompt: {prompt}")
    
    # Import Wan2GP's text encoder
    sys.path.insert(0, "D:/code/Wan2GP")
    
    import torch
    from models.minimax_h3.text_encoder import MiniMaxH3TextEncoder, load_h3_qwen_config
    
    # Load the config
    config_path = "D:/code/Wan2GP/ckpts/Qwen3-VL-32B-Instruct/config.json"
    config = load_h3_qwen_config(config_path)
    
    print(f"Text hidden size: {config.text_config.hidden_size}")
    print(f"Num layers: {config.text_config.num_hidden_layers}")
    
    # Load the model
    model = MiniMaxH3TextEncoder(config)
    
    # Load weights
    from safetensors.torch import load_file
    sd = load_file("D:/code/Wan2GP/ckpts/Qwen3-VL-32B-Instruct/Qwen3-VL-32B-Instruct-layer50_quanto_bf16_int8.safetensors")
    
    # Filter for text encoder keys
    text_sd = {}
    for k, v in sd.items():
        if k.startswith("language_model.") or k.startswith("model."):
            # Remove prefix
            new_key = k
            if new_key.startswith("language_model."):
                new_key = new_key[len("language_model."):]
            elif new_key.startswith("model."):
                new_key = new_key[len("model."):]
            text_sd[new_key] = v
    
    # Load weights
    missing, unexpected = model.load_state_dict(text_sd, strict=False)
    print(f"Missing keys: {len(missing)}, Unexpected keys: {len(unexpected)}")
    if missing:
        print(f"  First 5 missing: {missing[:5]}")
    
    model.eval()
    model.to("cpu")  # Run on CPU to save VRAM
    
    # Encode the prompt
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("D:/code/Wan2GP/ckpts/Qwen3-VL-32B-Instruct")
    
    # Tokenize
    inputs = tokenizer(prompt, return_tensors="pt", max_length=512, truncation=True)
    print(f"Input tokens: {inputs['input_ids'].shape}")
    
    with torch.no_grad():
        outputs = model(**inputs)
    
    # Get the embedding (last hidden state)
    if isinstance(outputs, (list, tuple)):
        embedding = outputs[0]
    elif hasattr(outputs, 'last_hidden_state'):
        embedding = outputs.last_hidden_state
    else:
        embedding = outputs
    
    print(f"Raw output shape: {embedding.shape}")
    
    # Take the mean across sequence dimension to get a single vector
    # Or take the CLS token (first token)
    embedding = embedding.mean(dim=1)  # [1, hidden_size]
    embedding = embedding.squeeze(0).float().numpy()  # [hidden_size]
    
    print(f"Embedding shape: {embedding.shape}")
    print(f"Embedding range: [{embedding.min():.6f}, {embedding.max():.6f}]")
    
    # Save
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    embedding.tofile(output_path)
    print(f"Saved to: {output_path}")
    
    # Also save as numpy
    np.save(output_path.replace('.bin', '.npy'), embedding)

if __name__ == "__main__":
    main()
