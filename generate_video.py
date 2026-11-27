#!/usr/bin/env python3
"""Generate conditioned video using Wan2GP H3 pipeline with 4B + ClipProj"""
import sys, os, torch, numpy as np

# Add Wan2GP to path
sys.path.insert(0, r'D:\code\Wan2GP')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')

# Check what we have
print("=== WuBuMM H3 Text Conditioning Pipeline ===")
print("1. 4B encoder output: build/qwen3vl_4b_embeds.f32")
print("2. ClipProj output: build/qwen3vl_4b_proj_embeds.f32")

# Load 4B embeddings
with open(r'C:\Users\eman5\WuBuMM\build\qwen3vl_4b_embeds.f32', 'rb') as f:
    seq, hidden = np.frombuffer(f.read(8), dtype=np.int32)
    embeds_4b = np.frombuffer(f.read(), dtype=np.float32).reshape(seq, hidden)
print(f"4B embeds: {embeds_4b.shape} (seq={seq}, hidden={hidden})")

# Load ClipProj output
with open(r'C:\Users\eman5\WuBuMM\build\qwen3vl_4b_proj_embeds.f32', 'rb') as f:
    seq2, hidden2 = np.frombuffer(f.read(8), dtype=np.int32)
    embeds_proj = np.frombuffer(f.read(), dtype=np.float32).reshape(seq2, hidden2)
print(f"ClipProj embeds: {embeds_proj.shape} (seq={seq2}, hidden={hidden2})")

# Check if Wan2GP can be imported
try:
    from models.minimax_h3.pipeline import MiniMaxH3Pipeline
    print("Wan2GP H3 pipeline imported OK")
except Exception as e:
    print(f"Cannot import Wan2GP pipeline: {e}")
    print("Will use manual pipeline...")

# Check GPU
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_mem / 1024**3:.1f} GB")
