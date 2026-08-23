"""Short-sequence TRUE per-layer reference (first N tokens) for C cross-check.
Reads 01_tokens.bin, takes first N token ids, runs the real model, dumps
per-layer LAST-token hidden states as F32.
Usage: NTOK=8 python tools/compare/ref_perlayer_short.py
"""
import os, sys, numpy as np
import torch
from transformers import AutoTokenizer, Qwen3ForCausalLM

MODEL_DIR = r"D:/1aivoice/WuBuMM/models/MiniMax-Music3"
OUT = r"E:/WuBuMM/build/reference_outputs/per_layer_short"
os.makedirs(OUT, exist_ok=True)
N = int(os.environ.get("NTOK", "8"))

tok = AutoTokenizer.from_pretrained(f'{MODEL_DIR}/tokenizer')
prompt = "Genre: acoustic pop. BPM: 96. Key: C major. Warm and intimate. Vocals: soft female lead. Arrangement: fingerpicked guitar."
lyrics = "[verse]\nMorning light filtering through the pine\nEvery quiet street is yours and mine\n[chorus]\nSoftly the world begins to breathe"
IM_START, IM_END = "<|im_start|>", "<|im_end|>"
CAPTION_START, CAPTION_END = "<|caption_start|>", "<|caption_end|>"
LYRICS_START, LYRICS_END = "<|lyrics_start|>", "<|lyrics_end|>"
AUDIO_START = "<|audio_start|>"
text = f"{IM_START}{CAPTION_START}{prompt}{CAPTION_END}{LYRICS_START}{lyrics}{LYRICS_END}{IM_END}{AUDIO_START}"
input_ids = tok(text, return_tensors="pt")["input_ids"][:, :N]  # first N tokens
print("tokens:", input_ids.shape[1], "ids:", input_ids[0].tolist())

llm = Qwen3ForCausalLM.from_pretrained(f'{MODEL_DIR}/language_model', torch_dtype=torch.bfloat16, device_map='cpu')
llm.eval()
with torch.no_grad():
    emb = llm.model.embed_tokens(input_ids).bfloat16()
    out = llm.model(inputs_embeds=emb, use_cache=True, output_hidden_states=True, return_dict=True)
    hs = out.hidden_states
    for li, h in enumerate(hs):
        for tt in range(h.shape[1]):
            arr = h[:, tt].detach().cpu().to(torch.float32).numpy().astype(np.float32)
            arr.tofile(os.path.join(OUT, f"tok_{tt:02d}_L{li:02d}.bin"))
print("DONE N=", N, "->", OUT)
