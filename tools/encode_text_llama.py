#!/usr/bin/env python3
"""Encode text using llama.cpp with GGUF Q4 model (CPU mode)."""
import sys
import os
import numpy as np

def main():
    prompt = sys.argv[1] if len(sys.argv) > 1 else "A beautiful sunset over the ocean"
    output_path = sys.argv[2] if len(sys.argv) > 2 else "build/text_embeds_raw.bin"
    
    sys.path.insert(0, "D:/code/Wan2GP")
    
    gguf_path = "D:/code/Wan2GP/ckpts/Qwen3-VL-32B-Instruct/qwen3vl-32B-MiniMax-H3-Q4_K_M.gguf"
    
    if not os.path.exists(gguf_path):
        print(f"ERROR: {gguf_path} not found")
        sys.exit(1)
    
    print(f"Loading GGUF: {gguf_path}")
    print(f"Prompt: {prompt}")
    
    from llama_cpp import Llama
    
    # Load with minimal GPU layers (CPU mode for compatibility)
    llm = Llama(
        model_path=gguf_path,
        n_ctx=2048,
        n_gpu_layers=0,  # CPU only
        embedding=True,
        verbose=False,
        n_threads=8,     # Use 8 CPU threads
    )
    
    print("Computing embedding...")
    result = llm.embed(prompt)
    embedding = np.array(result, dtype=np.float32)
    
    print(f"Embedding shape: {embedding.shape}")
    print(f"Embedding range: [{embedding.min():.6f}, {embedding.max():.6f}]")
    print(f"Embedding norm: {np.linalg.norm(embedding):.6f}")
    
    # Save
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    embedding.tofile(output_path)
    print(f"Saved to: {output_path}")

if __name__ == "__main__":
    main()
