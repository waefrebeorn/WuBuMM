#!/usr/bin/env python3
"""Generate H3 video using Wan2GP pipeline with 4B + ClipProj text encoder"""
import sys, os, torch, numpy as np, time

sys.path.insert(0, r'D:\code\Wan2GP')

print("=== Wan2GP H3 Video Generation (4B + ClipProj) ===")
print(f"CUDA: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_mem / 1024**3:.1f} GB")

# Check what models are available
ckpts = r'D:\code\Wan2GP\ckpts'
print(f"\nAvailable models in {ckpts}:")
for d in sorted(os.listdir(ckpts)):
    if 'h3' in d.lower() or 'MiniMax' in d or 'qwen' in d.lower() or 'clipproj' in d.lower():
        print(f"  {d}")

# Check ClipProj files
clipproj_dir = os.path.join(ckpts, 'clipproj')
if os.path.exists(clipproj_dir):
    print(f"\nClipProj files:")
    for f in sorted(os.listdir(clipproj_dir)):
        size = os.path.getsize(os.path.join(clipproj_dir, f))
        print(f"  {f} ({size/1024/1024:.1f} MB)")

# Check if we can import the pipeline
try:
    from transformers import AutoTokenizer
    print("\nTransformers available")
except:
    print("\nTransformers NOT available")

# Check for the text encoder model
qwen4b_path = os.path.join(ckpts, 'qwen3-vl-4b-safetensors')
if os.path.exists(qwen4b_path):
    print(f"\n4B safetensors available:")
    for f in sorted(os.listdir(qwen4b_path)):
        if not f.startswith('.'):
            size = os.path.getsize(os.path.join(qwen4b_path, f))
            print(f"  {f} ({size/1024/1024:.1f} MB)")

print("\n=== Plan ===")
print("1. Load 4B Qwen3-VL text encoder via transformers")
print("2. Encode prompt -> [L, 2560]")
print("3. Apply ClipProj -> [L, 5120]")
print("4. Load H3 pipeline with ClipProj")
print("5. Generate video")
print("\nNote: This requires the full Wan2GP pipeline setup.")
print("Alternative: Use the C11 WuBuMM engine with pre-computed embeddings.")
