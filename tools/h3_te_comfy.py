#!/usr/bin/env python3
"""h3_te_comfy.py -- correct MiniMax-H3 text conditioning, produced locally, no server.

`tools/h3_encode_text.py` (our own NVFP4-AWQ Qwen3-VL-32B implementation) does not reproduce
ComfyUI's conditioning: for the same prompt and the same tokenizer count it disagrees at cosine
0.0009 with the reference (rms 13.9 vs 46.2). Every prompt-following symptom in the engine traced
back to that, so the reference text stack is used as the front-end until the local encoder is fixed.

This loads ComfyUI's own CLIP for the H3 checkpoint, runs `clip.tokenize` + `encode_from_tokens_scheduled`
exactly as `MiniMaxH3ImageToVideo` does, and writes the engine's conditioning files:

    build/text_embeds_raw.bin        float32 [tokens, 5120]
    build/text_embeds_raw_meta.txt   shape=<tokens>x5120

Loading the 32B encoder costs a few tens of seconds and then each prompt is ~0.2 s, which is what
makes iterating on prompts practical.

    python tools/h3_te_comfy.py "a lone guitarist on a rooftop at sunset, ..."
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, "C:/AI_NVMe/pi3/ComfyUI_core")
os.chdir("C:/AI_NVMe/pi3/ComfyUI_core")

TE = "C:/AI_NVMe/pi3/models/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"


def load_clip():
    # The machine has no page file configured (AutomaticManagedPagefile=False), so a 40 GB
    # safetensors mmap dies with "paging file is too small (os error 1455)" or a bare segfault.
    # comfy caches cli_args at import time, so set the flag before importing anything from comfy.
    import comfy.cli_args as _cli
    _cli.args.disable_mmap = True
    import comfy.sd
    import comfy.utils
    comfy.utils.DISABLE_MMAP = True
    sd, metadata = comfy.utils.load_torch_file(TE, safe_load=True, return_metadata=True)
    sd, metadata = comfy.utils.convert_old_quants(sd, model_prefix="", metadata=metadata)
    clip = comfy.sd.load_text_encoder_state_dicts([sd], embedding_directory=None,
                                                 clip_type=comfy.sd.CLIPType.MINIMAX)
    return clip


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    prompt = " ".join(sys.argv[1:])
    clip = load_clip()
    tokens = clip.tokenize(prompt)
    out = clip.encode_from_tokens_scheduled(tokens)
    # out is a CONDITIONING list; entry[0] holds the tensors
    cond = out[0][0] if isinstance(out, (list, tuple)) else out
    t = cond.get("cross_attn") if isinstance(cond, dict) else None
    if t is None and isinstance(cond, dict):
        for k, v in cond.items():
            if torch.is_tensor(v) and v.dim() == 3:
                t = v
                break
    if t is None:
        t = cond
    t = t.float().cpu()
    if t.dim() == 3:
        t = t[0]
    arr = np.ascontiguousarray(t.numpy().astype(np.float32))
    outdir = "C:/Users/eman5/WuBuMM/build"
    arr.tofile(os.path.join(outdir, "text_embeds_raw.bin"))
    with open(os.path.join(outdir, "text_embeds_raw_meta.txt"), "w") as f:
        f.write("shape=%dx%d\n" % (arr.shape[0], arr.shape[1]))
        f.write("prompt=%s\n" % prompt.replace("\n", " "))
    print("tokens %d  dim %d  rms %.4f" % (arr.shape[0], arr.shape[1], float(np.sqrt((arr ** 2).mean()))))
    print("wrote build/text_embeds_raw.bin + meta")
    return 0


if __name__ == "__main__":
    sys.exit(main())
