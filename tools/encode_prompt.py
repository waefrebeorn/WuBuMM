#!/usr/bin/env python3
"""Encode a text prompt using Qwen3-VL for MiniMax-H3 text conditioning."""
import numpy as np
import sys
import os

# Try to use llama.cpp for GGUF inference (fast, low memory)
try:
    from llama_cpp import Llama
    HAS_LLAMA_CPP = True
except ImportError:
    HAS_LLAMA_CPP = False

def encode_with_llama_cpp(gguf_path, prompt):
    """Encode using llama.cpp (GGUF)."""
    print(f"Loading GGUF model: {gguf_path}")
    llm = Llama(
        model_path=gguf_path,
        n_ctx=2048,
        n_gpu_layers=20,  # Offload what we can to GPU
        embedding=True,   # We want embeddings, not generation
        verbose=False
    )
    
    # Get the embedding
    result = llm.embed(prompt)
    embedding = np.array(result, dtype=np.float32)
    print(f"Embedding shape: {embedding.shape}")
    print(f"Embedding range: [{embedding.min():.6f}, {embedding.max():.6f}]")
    return embedding

def encode_with_transformers(gguf_path, prompt):
    """Encode using transformers (fallback)."""
    from transformers import AutoModel, AutoProcessor
    import torch
    
    # For MiniMax-H3, we need the text encoder model
    model_dir = os.path.dirname(gguf_path)
    
    print(f"Loading model from: {model_dir}")
    model = AutoModel.from_pretrained(
        model_dir,
        trust_remote_code=True,
        torch_dtype=torch.float16,
        device_map="auto"
    )
    processor = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True)
    
    # Encode
    inputs = processor(text=prompt, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)
        # Get the last hidden state or pooler output
        if hasattr(outputs, 'last_hidden_state'):
            embedding = outputs.last_hidden_state.mean(dim=1).float().numpy().flatten()
        elif hasattr(outputs, 'pooler_output'):
            embedding = outputs.pooler_output.float().numpy().flatten()
        else:
            embedding = outputs[0].mean(dim=1).float().numpy().flatten()
    
    print(f"Embedding shape: {embedding.shape}")
    print(f"Embedding range: [{embedding.min():.6f}, {embedding.max():.6f}]")
    return embedding

def main():
    prompt = sys.argv[1] if len(sys.argv) > 1 else "A beautiful sunset over the ocean with waves crashing on the shore"
    output_path = sys.argv[2] if len(sys.argv) > 2 else "build/text_embedding.bin"
    
    gguf_path = "D:/code/Wan2GP/ckpts/Qwen3-VL-32B-Instruct/qwen3vl-32B-MiniMax-H3-Q4_K_M.gguf"
    
    if not os.path.exists(gguf_path):
        print(f"ERROR: GGUF file not found: {gguf_path}")
        sys.exit(1)
    
    print(f"Prompt: {prompt}")
    print(f"GGUF: {gguf_path}")
    
    if HAS_LLAMA_CPP:
        print("Using llama.cpp for encoding...")
        embedding = encode_with_llama_cpp(gguf_path, prompt)
    else:
        print("llama.cpp not available, using transformers...")
        embedding = encode_with_transformers(gguf_path, prompt)
    
    # Save as raw float32
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    embedding.tofile(output_path)
    print(f"Saved embedding to: {output_path} ({embedding.size} floats, {embedding.size * 4} bytes)")
    
    # Also save as numpy for easy loading
    np.save(output_path.replace('.bin', '.npy'), embedding)
    print(f"Saved numpy to: {output_path.replace('.bin', '.npy')}")

if __name__ == "__main__":
    main()
