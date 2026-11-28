"""h3_ref_textenc_torch.py — per-token reference conditioning for MiniMax-H3 (torch, CPU).

The reference conditioning is the per-token, UNNORMALISED hidden state after LM layer 50
(comfy/text_encoders/minimax.py). Both existing runners destroy that structure:

    tools/encode_text_llama.py : llm.embed(prompt)          -> llama.cpp pools the sequence
    tools/encode_prompt_v2.py  : embedding.mean(dim=1)      -> mean over tokens

and the llama.cpp build in Wan2GP's venv has no `pooling_type` argument, so that route cannot be
fixed there. This script loads the SAME truncated layer-50 checkpoint through Wan2GP's own
MiniMaxH3TextEncoder and takes `last_hidden_state` untouched.

Two details taken from the reference rather than assumed:
  * NO chat template and NO special tokens - minimax.py: "The H3 presentation is NOT
    chat-templated: token ids are raw prompt/label text (no special tokens)". So the tokenizer is
    called with add_special_tokens=False.
  * NO final norm - the converted checkpoint is truncated at layer 50, so the last hidden state
    IS the conditioning; applying a norm afterwards would shift it out of the target space.

Runs on CPU (26.7 GB resident). Offline reference generator, not a request-path component.

Usage: python tools/h3_ref_textenc_torch.py "<prompt>" [out.bin]
"""
import json
import os
import sys

import numpy as np

CKPT = "D:/code/Wan2GP/ckpts/Qwen3-VL-32B-Instruct/Qwen3-VL-32B-Instruct-layer50_quanto_bf16_int8.safetensors"
TOKDIR = "D:/code/Wan2GP/ckpts/Qwen3-VL-32B-Instruct"
CFG = TOKDIR + "/config.json"


def main():
    prompt = sys.argv[1] if len(sys.argv) > 1 else "a steam train crossing a stone viaduct"
    out = sys.argv[2] if len(sys.argv) > 2 else "build/text_embeds_ref.bin"

    sys.path.insert(0, "D:/code/Wan2GP")
    import torch
    from safetensors.torch import load_file
    from transformers import AutoTokenizer
    from models.minimax_h3.text_encoder import MiniMaxH3TextEncoder, load_h3_qwen_config

    config = load_h3_qwen_config(CFG)
    model = MiniMaxH3TextEncoder(config)

    sd = load_file(CKPT)
    text_sd = {}
    for k, v in sd.items():
        nk = k
        if nk.startswith("language_model."):
            nk = nk[len("language_model."):]
        elif nk.startswith("model."):
            nk = nk[len("model."):]
        text_sd[nk] = v
    missing, unexpected = model.load_state_dict(text_sd, strict=False)
    print(f"weights: {len(text_sd)} tensors, {len(missing)} missing, {len(unexpected)} unexpected")
    if missing[:3]:
        print("  first missing:", missing[:3])
    model.eval().to("cpu")

    tok = AutoTokenizer.from_pretrained(TOKDIR)
    # raw text, no special tokens (the reference does not chat-template H3)
    inputs = tok(prompt, return_tensors="pt", max_length=512, truncation=True,
                 add_special_tokens=False)
    ntok = int(inputs["input_ids"].shape[1])
    print(f"prompt -> {ntok} tokens (no special tokens)")

    with torch.no_grad():
        o = model(**inputs)
    if isinstance(o, (list, tuple)):
        h = o[0]
    elif hasattr(o, "last_hidden_state"):
        h = o.last_hidden_state
    else:
        h = o
    print(f"last_hidden_state {tuple(h.shape)}")

    if h.dim() == 3:
        v = h[0].float().numpy()
    elif h.dim() == 2:
        v = h.float().numpy()
    else:
        print(f"ERROR: unexpected rank {h.dim()}", file=sys.stderr)
        return 2

    # per-token, untouched: no mean, no norm
    print(f"shape {v.shape}  rms {np.sqrt((v ** 2).mean()):.4f}  "
          f"range [{v.min():.4f}, {v.max():.4f}]")
    print("  engine expectation: unnormalised layer-50 scale (rms ~13); rms ~1 means wrong space")

    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    v.astype(np.float32).tofile(out)
    with open(out + "_meta.txt", "w", newline="\n") as f:
        f.write(f"shape={v.shape[0]}x{v.shape[1]}\ndtype=float32\n")
    print(f"wrote {out} (+_meta.txt)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
