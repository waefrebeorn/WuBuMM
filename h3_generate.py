#!/usr/bin/env python3
"""
h3_generate.py — Generate conditioned video using Wan2GP + pre-computed embeddings.
Converts all model weights to bfloat16 for mmgp compatibility.
"""
import sys, os, time
import numpy as np

WGP = r'D:\code\Wan2GP'
sys.path.insert(0, WGP)
os.chdir(WGP)

print("=== H3 Video Generation (Wan2GP + 4B ClipProj) ===")

text_path = sys.argv[1] if len(sys.argv) > 1 else r'C:\Users\eman5\WuBuMM\build\h3_conditioned.f32'
output_path = sys.argv[2] if len(sys.argv) > 2 else r'C:\Users\eman5\WuBuMM\build\output.mp4'
height = int(sys.argv[3]) if len(sys.argv) > 3 else 480
width = int(sys.argv[4]) if len(sys.argv) > 4 else 832
steps = int(sys.argv[5]) if len(sys.argv) > 5 else 4

# Load text embeddings
print(f"Loading embeddings...")
with open(text_path, 'rb') as f:
    seq, hidden = np.frombuffer(f.read(8), dtype=np.int32)
    text_embeds = np.frombuffer(f.read(), dtype=np.float32).reshape(seq, hidden).copy()
print(f"  Shape: {text_embeds.shape}")

import torch
print(f"CUDA: {torch.cuda.is_available()}, GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A'}")

from mmgp import offload
from models.minimax_h3.minimax_h3_main import model_factory
from models.minimax_h3.minimax_h3_handler import FL2VA_ARCHITECTURE

ckpts = r'D:\code\Wan2GP\ckpts'
model_filename = [os.path.join(ckpts, 'MiniMax-H3-FL2VA-pruned_rank8_int8_convrot.safetensors')]
text_encoder_path = os.path.join(ckpts, 'Qwen3-VL-32B-Instruct',
    'Qwen3-VL-32B-Instruct-layer50_quanto_bf16_int8.safetensors')

print("Creating pipeline...")
t0 = time.time()
pipeline = model_factory(
    model_filename, text_encoder_path,
    qkv_splitting=True, dtype=torch.bfloat16, VAE_dtype=torch.float16,
    model_type=FL2VA_ARCHITECTURE, reference_mode=False,
)
print(f"Pipeline ready in {time.time()-t0:.1f}s")

# Convert ALL model components to bfloat16 (required for mmgp)
print("Converting all models to bfloat16...")
pipeline.transformer.to(torch.bfloat16)
pipeline.text_encoder.to(torch.bfloat16)
if hasattr(pipeline, 'visual'):
    pipeline.visual.to(torch.bfloat16)
if hasattr(pipeline, 'video_encoder') and hasattr(pipeline.video_encoder, 'encoder'):
    pipeline.video_encoder.encoder.to(torch.bfloat16)
    pipeline.video_encoder.quant_conv.to(torch.bfloat16)
if hasattr(pipeline, 'video_decoder'):
    pipeline.video_decoder.post_quant_conv.to(torch.bfloat16)
    pipeline.video_decoder.decoder.to(torch.bfloat16)
if hasattr(pipeline, 'audio_vae'):
    pipeline.audio_vae.to(torch.bfloat16)
if hasattr(pipeline, 'latent_upscaler'):
    pipeline.latent_upscaler.to(torch.bfloat16)
print("  Done")

# Setup mmgp offloading
print("Setting up mmgp offloading...")
pipe_dict = {
    "transformer": pipeline.transformer,
    "text_encoder": pipeline.text_encoder,
    "vae": pipeline.video_decoder,
}
# Add optional components
for key in ["vision_encoder", "video_encoder", "audio_vae", "latent_upscaler"]:
    val = getattr(pipeline, key, None)
    if val is not None:
        pipe_dict[key] = val

offloadobj = offload.profile(pipe_dict, profile_no=4, perc_reserved_mem_max=0.6,
                             quantizeTransformer=False)
print("Offload profile created")

# Monkey-patch text encoder
print("Patching text encoder...")
text_embeds_t = torch.from_numpy(text_embeds).to(torch.bfloat16)
text_tags = torch.ones(seq, dtype=torch.long)

def fake_encode(prompt, presentation, device, dtype):
    return text_embeds_t.to(device=device, dtype=dtype), text_tags.to(device=device)

pipeline.text_encoder.encode = fake_encode
pipeline.set_offload_handoff(offloadobj, offloadobj)

# Generate
prompt = "SpongeBob SquarePants in outer space meets Donkey Kong the giant monkey"
print(f"\nGenerating: {prompt}")
print(f"  {height}x{width}, {steps} steps")

t0 = time.time()
try:
    with offloadobj:
        result = pipeline.generate(
            input_prompt=prompt,
            frame_num=49, height=height, width=width,
            sampling_steps=steps, seed=42,
        )
    print(f"Done in {time.time()-t0:.1f}s")
except Exception as e:
    print(f"Failed: {e}")
    import traceback
    traceback.print_exc()

offloadobj.release()
