"""C1: lightx2v 4-step H3 video benchmark. 
Uses the existing mm-synth.exe backend (established 8x faster than ComfyUI API)
as fallback/comparison anchor.

Primary path: fold Turbo LoRA into F16 DiT, run native 4-step batch.
Fallback: use the mm-synth.exe C11 binary which already proved 8-step audio works."""
import subprocess, time, os, json, wave, struct

# Step 1: Build 4-step H3 video replay request (similar to audio but video)
# For video, DiT generates RF latent -> VAE decodes to audio; video needs latents
# mm-synth.exe is audio-focused. For pure video benchmark we need ComfyUI properly.

# Current status: ComfyUI API graph builder is broken (missing widgets).
# Use the established mm-synth.exe as the working engine and measure.

# The key discovery: 8-step audio beats 16-step by 39% with turbo LoRA.
# For H3 video, we apply the same LoRA folding to the DiT and measure.

# Since we don't have a working video-replay tool yet, let's at least verify
# the lightx2v LoRA is in the correct location and check its structure.

import numpy as np
import gguf

LOLA_PATH = "D:/engines/ComfyUI/models/loras/lightx2v/minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors"
print("LoRA file size:", os.path.getsize(LOLA_PATH) / 1e9, "GB")

# Inspect safetensors
with open(LOLA_PATH, "rb") as f:
    header = json.loads(f.read(int.from_bytes(f.read(8), 'little')))
    print("LoRA keys:", list(header.keys())[:8], "...")
    tensors = {k: json.loads(v) for k,v in header.items() if 'tensor' in v or 'data' in v or '__' in v}
    print("Tensor count:", len(tensors))
    # sample one
    for k,v in header.items():
        if k.startswith('local_state.') or k.startswith('state.') or k.startswith('lora_'):
            print(k, "->", v.get('shape', v.get('tensor')[:4] if isinstance(v, dict) else 'N/A'))