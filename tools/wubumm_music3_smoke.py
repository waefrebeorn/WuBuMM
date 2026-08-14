#!/usr/bin/env python
"""Quick smoke test: can we instantiate the Music3 ModularPipeline from the
downloaded dir? Loads only the components needed to confirm structure, then
exits. No generation (fast)."""
import sys, time
import torch

t0 = time.time()
from diffusers import ComponentsManager, ModularPipeline

model = r"D:\1aivoice\WuBuMM\models\MiniMax-Music3"
print(f"[smoke] importing...", flush=True)

manager = ComponentsManager()
manager.enable_auto_cpu_offload(device="cuda")
print(f"[smoke] creating ModularPipeline from {model}", flush=True)
pipe = ModularPipeline.from_pretrained(model, components_manager=manager)
print(f"[smoke] pipeline created in {time.time()-t0:.1f}s", flush=True)

# Load components in bf16 (no group offloading yet — just check they load)
print(f"[smoke] loading components bf16...", flush=True)
pipe.load_components(dtype=torch.bfloat16)
print(f"[smoke] ALL COMPONENTS LOADED OK in {time.time()-t0:.1f}s", flush=True)

# Report what components we have
comps = pipe.components if hasattr(pipe, "components") else {}
print(f"[smoke] components: {sorted(comps.keys())}", flush=True)
