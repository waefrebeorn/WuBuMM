#!/usr/bin/env python3
"""Extract text embeddings from Wan2GP for use in our C DiT pipeline.
This script initializes Wan2GP, encodes a prompt, and saves the embeddings.
"""
import sys, os
os.chdir("D:/code/Wan2GP")
sys.path.insert(0, "D:/code/Wan2GP")

import numpy as np
import torch

# We need to monkeypatch the transformer to capture text embeddings
from models.minimax_h3 import transformer as transformer_module

original_forward = transformer_module.MiniMaxH3Transformer3D.forward

captured_embeddings = {}

def patched_forward(self, video_x, audio_x, sigma_video, sigma_audio, context, payload, **kwargs):
    # Capture text embeddings before the forward pass
    device = video_x.device
    dtype = self.dtype or next(self.blocks.parameters()).blocks[0].norm1.weight.dtype
    
    # Process text embeddings
    text_embeds = context[0]
    if text_embeds.shape[-1] != self.hidden_size:
        text_embeds = self.preprocess_text_embeds(context)[0]
    
    # Get layout
    text_tags = payload["text_token_tags"].view(-1).cpu()
    layout = self._layout(text_tags, video_x.shape[2], video_x.shape[3], video_x.shape[4], audio_x.shape[-1], payload)
    
    captured_embeddings['text_embeds'] = text_embeds.detach().cpu().float().numpy()
    captured_embeddings['text_indices'] = layout.text_indices.detach().cpu().numpy()
    captured_embeddings['video_indices'] = layout.video_indices.detach().cpu().numpy()
    captured_embeddings['sequence_length'] = layout.sequence_length
    captured_embeddings['text_tags'] = text_tags.numpy()
    
    print(f"Captured text embeddings: shape={text_embeds.shape}, dtype={text_embeds.dtype}")
    print(f"Text indices: {layout.text_indices.shape}, max={layout.text_indices.max().item()}")
    print(f"Video indices: {layout.video_indices.shape}, max={layout.video_indices.max().item()}")
    print(f"Sequence length: {layout.sequence_length}")
    
    # Call original forward
    return original_forward(self, video_x, audio_x, sigma_video, sigma_audio, context, payload, **kwargs)

transformer_module.MiniMaxH3Transformer3D.forward = patched_forward

# Now run Wan2GP
from shared.api import init
from pathlib import Path

print("Initializing Wan2GP...")
session = init(root=Path('D:/code/Wan2GP'), cli_args=['--attention','sdpa','--profile','4'])

job = session.submit_task({
    'model_type': 'minimax_h3_fl2va_pruned',
    'prompt': 'a cat sitting on a red couch',
    'resolution': '448x256',
    'num_inference_steps': 4,
    'video_length': 28,
    'duration_seconds': 2,
    'force_fps': 24,
})

print("Generating (this captures embeddings on first call)...")
result = job.result()
print("Done!")
print("Files:", result.generated_files)

# Save embeddings
if captured_embeddings:
    np.savez("C:/Users/eman5/WuBuMM/build/text_embeddings.npz",
             text_embeds=captured_embeddings['text_embeds'],
             text_indices=captured_embeddings['text_indices'],
             video_indices=captured_embeddings['video_indices'],
             sequence_length=captured_embeddings['sequence_length'],
             text_tags=captured_embeddings['text_tags'])
    print("Saved embeddings to build/text_embeddings.npz")
else:
    print("WARNING: No embeddings captured!")
