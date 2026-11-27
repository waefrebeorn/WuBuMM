#!/usr/bin/env python3
"""Use Wan2GP's mmgp to run H3 pipeline programmatically"""
import sys, os, time
import numpy as np
import torch

sys.path.insert(0, r'D:\code\Wan2GP')

print("=== Importing Wan2GP modules ===")

# Import mmgp for offloading
try:
    from mmgp import offload, profile_type
    print("mmgp imported OK")
except Exception as e:
    print(f"mmgp import failed: {e}")
    sys.exit(1)

# Import the H3 pipeline
try:
    from models.minimax_h3.pipeline import MiniMaxH3Pipeline
    print("MiniMaxH3Pipeline imported OK")
except Exception as e:
    print(f"Pipeline import failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Import the handler to get model paths
try:
    from models.minimax_h3.minimax_h3_handler import (
        REPO_ID, VIDEO_VAE_FILE, AUDIO_VAE_FILE, TEXT_ENCODER_FOLDER,
        FL2VA_ARCHITECTURE
    )
    print(f"REPO_ID: {REPO_ID}")
    print(f"VIDEO_VAE_FILE: {VIDEO_VAE_FILE}")
except Exception as e:
    print(f"Handler import failed: {e}")

print("\n=== Pipeline setup ===")
print("Creating pipeline...")

# The pipeline needs:
# - transformer (H3 DiT)
# - text_encoder (Qwen3-VL)
# - video_vae
# - audio_vae
# - latent_upscaler

# Check what files we have
ckpts = r'D:\code\Wan2GP\ckpts'
print(f"\nCheckpoint dir: {ckpts}")
for f in sorted(os.listdir(ckpts)):
    if 'MiniMax' in f or 'h3' in f.lower():
        fpath = os.path.join(ckpts, f)
        if os.path.isfile(fpath):
            print(f"  {f} ({os.path.getsize(fpath)/1024**3:.2f} GB)")

print("\n=== Next steps ===")
print("1. Load transformer with mmgp offloading")
print("2. Load text encoder (4B + ClipProj)")
print("3. Load VAE")
print("4. Run denoising loop")
print("5. Decode video")
