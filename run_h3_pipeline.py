#!/usr/bin/env python3
"""Generate H3 video using Wan2GP model_factory with mmgp offloading"""
import sys, os, time, gc
import numpy as np
import torch

sys.path.insert(0, r'D:\code\Wan2GP')

print("=== H3 Video Generation via Wan2GP ===")
print(f"CUDA: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name}, VRAM: {props.total_memory / 1024**3:.1f} GB")

# Import model_factory
print("\nImporting model_factory...")
from models.minimax_h3.minimax_h3_main import model_factory, TEXT_ENCODER_FOLDER, VIDEO_VAE_FILE, AUDIO_VAE_FILE
from models.minimax_h3.minimax_h3_handler import FL2VA_ARCHITECTURE, TEXT_ENCODER_BF16

# Model paths
ckpts = r'D:\code\Wan2GP\ckpts'
model_filename = os.path.join(ckpts, 'MiniMax-H3-FL2VA-pruned_rank8_int8_convrot.safetensors')
text_encoder_filename = os.path.join(ckpts, TEXT_ENCODER_FOLDER, TEXT_ENCODER_BF16)

print(f"Transformer: {model_filename}")
print(f"  Exists: {os.path.exists(model_filename)}")
print(f"Text encoder: {text_encoder_filename}")
print(f"  Exists: {os.path.exists(text_encoder_filename)}")

# Check if text encoder exists
if not os.path.exists(text_encoder_filename):
    # Try alternative
    alt_paths = [
        os.path.join(ckpts, 'Qwen3-VL-32B-Instruct', 'Qwen3-VL-32B-Instruct-layer50_quanto_bf16_int8.safetensors'),
        os.path.join(ckpts, 'Qwen3-VL-32B-Instruct'),
    ]
    for alt in alt_paths:
        if os.path.exists(alt):
            print(f"  Alternative: {alt}")
            text_encoder_filename = alt
            break

print(f"\nUsing text encoder: {text_encoder_filename}")

# Create pipeline with mmgp offloading
print("\nCreating pipeline (this may take a while)...")
start = time.time()

# Change to Wan2GP directory so file locator works
os.chdir(r'D:\code\Wan2GP')

try:
    pipeline = model_factory(
        model_filename,
        text_encoder_filename,
        qkv_splitting=True,
        dtype=torch.bfloat16,
        VAE_dtype=torch.float16,
        model_type=FL2VA_ARCHITECTURE,
        reference_mode=False,
    )
    print(f"Pipeline created in {time.time()-start:.1f}s")
except Exception as e:
    print(f"Pipeline creation failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print(f"\nPipeline: {type(pipeline)}")
print(f"Transformer: {type(pipeline.transformer)}")
