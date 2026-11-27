#!/usr/bin/env python3
"""
tokenize.py — Tokenize lyrics/prompt using the real Music3 Qwen2 tokenizer.
Saves token IDs to a binary file for C11 consumption.

Usage: python tokenize.py "lyrics text" output_tokens.bin
"""
import sys
import os
import struct

MODEL_DIR = r"D:/1aivoice/WuBuMM/models/MiniMax-Music3"

def main():
    text = sys.argv[1] if len(sys.argv) > 1 else """[Verse]
Morning light filtering through the pine
Every quiet street is yours and mine
[Chorus]
Softly the world begins to breathe"""
    output = sys.argv[2] if len(sys.argv) > 2 else "D:/WuBuMM_build/tokens.bin"
    
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(os.path.join(MODEL_DIR, "tokenizer", "tokenizer.json"))
    
    # Tokenize
    encoding = tokenizer.encode(text)
    tokens = encoding.ids
    
    print(f"Text: {text[:60]}...")
    print(f"Tokens: {len(tokens)}")
    print(f"First 20: {tokens[:20]}")
    
    # Save as binary (int32)
    with open(output, "wb") as f:
        for t in tokens:
            f.write(struct.pack("<i", t))
    
    print(f"Saved to {output}")
    
    # Also save the token count in a header file for C
    header_path = output.replace(".bin", "_info.txt")
    with open(header_path, "w") as f:
        f.write(f"{len(tokens)}\n")
    print(f"Token count saved to {header_path}")

if __name__ == "__main__":
    main()
