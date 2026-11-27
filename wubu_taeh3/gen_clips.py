#!/usr/bin/env python
"""Generate N clips with a given LoRA, save latents."""
import os, sys, json, time
sys.path.insert(0, "D:/engines/ComfyUI")
sys.path.insert(0, "C:/Users/eman5/WuBuMM")

from wubu_h3_run import build_api_graph, DEFAULT_KWARGS

def generate(prompt, seed, lora_env):
    os.environ["H3_LORA"] = lora_env
    kwargs = DEFAULT_KWARGS.copy()
    kwargs["prompt"] = prompt
    kwargs["seed"] = seed
    return build_api_graph(**kwargs)

if __name__ == "__main__":
    import sys
    lora = sys.argv[1]  # "turbo" or "flashgen"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    
    prompts = [
        "Formula 1 car cornering at high speed, motion blur, sparks flying",
        "Underwater coral reef with sharks passing overhead, sun rays filtering through water",
        "Wildfire spreading through forest at night, embers flying, intense orange glow",
    ]
    
    for i in range(n):
        print(f"[{lora}] Generating clip {i+1}/{n}...")
        t0 = time.time()
        result = generate(prompts[i], seed=42+i, lora_env=lora)
        t1 = time.time()
        print(f"[{lora}] Clip {i+1} done in {t1-t0:.1f}s")
        # The build_api_graph should save latents via WubuLatentTap
        # Check if latent was saved
        latent_dir = pathlib.Path("D:/WuBuMM_build/h3_latents")
        latents = list(latent_dir.glob("*.safetensors"))
        print(f"[{lora}] Total latents now: {len(latents)}")
