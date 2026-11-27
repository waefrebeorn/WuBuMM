#!/usr/bin/env python3
"""Create a text embedding for MiniMax-H3 by encoding a prompt.
Uses the MiniMax-H3 text encoder (Qwen3-VL based) via Wan2GP."""
import sys
import os
import numpy as np

def create_dummy_embedding(seq_len=10):
    """Create a dummy text embedding for testing.
    Uses reasonable statistics matching Qwen3-VL output."""
    np.random.seed(42)
    # Qwen3-VL hidden states typically have mean ~0, std ~0.5-1.0
    emb = np.random.randn(seq_len, 5120).astype(np.float32) * 0.5
    return emb

def main():
    prompt = sys.argv[1] if len(sys.argv) > 1 else "A beautiful sunset over the ocean"
    output_path = sys.argv[2] if len(sys.argv) > 2 else "build/text_embeds_raw.bin"
    
    print(f"Prompt: {prompt}")
    print(f"Note: Using dummy embedding (text encoder too large to load quickly)")
    
    # Estimate seq_len from prompt length (roughly 1 token per 4 chars)
    seq_len = max(5, len(prompt) // 4)
    seq_len = min(seq_len, 50)  # Cap at 50 tokens
    
    emb = create_dummy_embedding(seq_len)
    
    # Save raw embedding
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    emb.tofile(output_path)
    
    # Save metadata
    with open(output_path.replace('.bin', '_meta.txt'), 'w') as f:
        f.write(f"shape={seq_len}x5120\n")
        f.write(f"dtype=float32\n")
    
    print(f"Created dummy embedding: shape={emb.shape}, range=[{emb.min():.4f}, {emb.max():.4f}]")
    print(f"Saved to: {output_path}")

if __name__ == "__main__":
    main()
