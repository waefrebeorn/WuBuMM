#!/usr/bin/env python3
"""Generate H3 video using Wan2GP pipeline with mmgp offloading"""
import sys, os, time
import numpy as np
import torch
from mmgp import offload

sys.path.insert(0, r'D:\code\Wan2GP')
os.chdir(r'D:\code\Wan2GP')

print("=== H3 Video Generation (mmgp offloading) ===")

from models.minimax_h3.minimax_h3_main import model_factory
from models.minimax_h3.minimax_h3_handler import FL2VA_ARCHITECTURE

ckpts = r'D:\code\Wan2GP\ckpts'
model_filename = [os.path.join(ckpts, 'MiniMax-H3-FL2VA-pruned_rank8_int8_convrot.safetensors')]
text_encoder_path = os.path.join(ckpts, 'Qwen3-VL-32B-Instruct', 'Qwen3-VL-32B-Instruct-layer50_quanto_bf16_int8.safetensors')

print("Creating pipeline...")
start = time.time()
pipeline = model_factory(
    model_filename,
    text_encoder_path,
    qkv_splitting=True,
    dtype=torch.bfloat16,
    VAE_dtype=torch.float16,
    model_type=FL2VA_ARCHITECTURE,
    reference_mode=False,
)
print(f"Pipeline ready in {time.time()-start:.1f}s")

# Create pipe dict for mmgp
pipe = {
    "transformer": pipeline.transformer,
    "text_encoder": pipeline.text_encoder.language_model,
    "vision_encoder": pipeline.text_encoder.visual,
    "vae": pipeline.video_decoder,
    "video_encoder": pipeline.video_encoder,
    "audio_vae": pipeline.audio_vae,
    "latent_upscaler": pipeline.latent_upscaler,
}

# Setup mmgp offloading
print("Setting up mmgp offloading...")
try:
    offloadobj = offload.profile(pipe, profile_no=4, perc_reserved_mem_max=0.6,
                                 quantizeTransformer=False)
    print("Offload profile created")
except Exception as e:
    print(f"Profile failed: {e}")
    print("Using manual device management...")
    offloadobj = None

# Monkey-patch text encoder
print("\nLoading pre-computed embeddings...")
with open(r'C:\Users\eman5\WuBuMM\build\h3_conditioned.f32', 'rb') as f:
    seq, hidden_dim = np.frombuffer(f.read(8), dtype=np.int32)
    text_embeds = np.frombuffer(f.read(), dtype=np.float32).reshape(seq, hidden_dim)

text_embeds_t = torch.from_numpy(text_embeds.copy()).to(torch.bfloat16)
text_tags = torch.ones(seq, dtype=torch.long)
print(f"Text embeds: {text_embeds_t.shape}")

def fake_encode(prompt, presentation, device, dtype):
    return text_embeds_t.to(dtype), text_tags

pipeline.text_encoder.encode = fake_encode
print("Text encoder patched!")

# Generate
prompt = "SpongeBob SquarePants in outer space meets Donkey Kong the giant monkey"
print(f"\nGenerating video...")
start = time.time()

try:
    with offloadobj:
        result = pipeline.generate(
            input_prompt=prompt,
            frame_num=49,
            height=480,
            width=832,
            sampling_steps=4,
            seed=42,
        )
    print(f"Done in {time.time()-start:.1f}s")
    print(f"Result: {type(result)}")

    # Save video if available
    if isinstance(result, (list, tuple)):
        for i, r in enumerate(result):
            print(f"  [{i}]: {type(r)}")
            if hasattr(r, 'save'):
                outpath = fr'C:\Users\eman5\WuBuMM\build\output_video_{i}.mp4'
                r.save(outpath)
                print(f"  Saved to {outpath}")
            elif hasattr(r, 'shape'):
                print(f"  Shape: {r.shape}")

except Exception as e:
    print(f"Failed: {e}")
    import traceback
    traceback.print_exc()

offloadobj.release()
