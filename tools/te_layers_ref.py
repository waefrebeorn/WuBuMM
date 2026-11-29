"""te_layers_ref.py -- reference per-layer rms from ComfyUI's MiniMax H3 text encoder.

Loads only the text encoder (not the diffusion model), hooks every transformer layer, and prints the
output rms per layer for one prompt so it can be diffed against the 24 lines tools/h3_encode_text.py
already emits. First diverging layer names the text-path bug.

    C:/AI_NVMe/pi3/venv/Scripts/python.exe tools/te_layers_ref.py "prompt here"
"""
import sys

sys.path.insert(0, "C:/AI_NVMe/pi3/ComfyUI_core")

import comfy.cli_args                                          # noqa: E402
comfy.cli_args.args.disable_mmap = True                        # no page file on this box (os error 1455)

import torch                                                   # noqa: E402
import comfy.sd                                                # noqa: E402

TE = "C:/AI_NVMe/pi3/models/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"

prompt = sys.argv[1] if len(sys.argv) > 1 else "a lone guitarist on a rooftop at sunset, cinematic"

clip = comfy.sd.load_clip(ckpt_paths=[TE], embedding_directory=None, clip_type=comfy.sd.CLIPType.MINIMAX)

model = clip.cond_stage_model
print(f"TE class: {type(model).__name__}", flush=True)

hooked = []


def hook(name):
    def fn(mod, inp, out):
        t = out[0] if isinstance(out, (tuple, list)) else out
        if torch.is_tensor(t) and t.dtype.is_floating_point:
            r = t.float().pow(2).mean().sqrt().item()
            print(f"  {name:40s} rms {r:10.5f}", flush=True)
    return fn


for name, mod in model.named_modules():
    # one hook per transformer block, on the block itself
    parts = name.split(".")
    if len(parts) >= 2 and parts[-2] == "layers" and parts[-1].isdigit():
        mod.register_forward_hook(hook(name))
        hooked.append(name)

print(f"hooked {len(hooked)} layers", flush=True)

tokens = clip.tokenize(prompt)
out = clip.encode_from_tokens_scheduled(tokens)
t = out[0][0]
print(f"\nFINAL conditioning: shape {tuple(t.shape)} rms {t.float().pow(2).mean().sqrt().item():.5f}"
      f"  (all {len(out)} cond entries)", flush=True)
