#!/usr/bin/env python3
"""Generate conditional and unconditional token files for Music3 CFG."""
import struct
from tokenizers import Tokenizer

tok = Tokenizer.from_file(r"D:/1aivoice/WuBuMM/models/MiniMax-Music3/tokenizer/tokenizer.json")

IM_START, IM_END = "<|im_start|>", "<|im_end|>"
CAPTION_START, CAPTION_END = "<|caption_start|>", "<|caption_end|>"
LYRICS_START, LYRICS_END = "<|lyrics_start|>", "<|lyrics_end|>"
AUDIO_START = "<|audio_start|>"

prompt = "Genre: acoustic pop. BPM: 96. Key: C major. Warm and intimate. Vocals: soft female lead. Arrangement: fingerpicked guitar."
lyrics = """[verse]
Morning light filtering through the pine
Every quiet street is yours and mine
[chorus]
Softly the world begins to breathe"""

# Conditional: full prompt
cond_text = f"{IM_START}{CAPTION_START}{prompt}{CAPTION_END}{LYRICS_START}{lyrics}{LYRICS_END}{IM_END}{AUDIO_START}"
cond_tokens = tok.encode(cond_text).ids

# Unconditional: replace caption/lyrics content with CFG token (151654)
# From the Python code: unconditional_ids[:, 1:-2] = AUDIO_CFG_TOKEN_ID
uncond_tokens = cond_tokens.copy()
# Replace everything between first and last 2 tokens with CFG token
for i in range(1, len(uncond_tokens) - 2):
    uncond_tokens[i] = 151654  # AUDIO_CFG_TOKEN_ID

print(f"Cond tokens: {len(cond_tokens)}")
print(f"Uncond tokens: {len(uncond_tokens)}")
print(f"Cond first 10: {cond_tokens[:10]}")
print(f"Uncond first 10: {uncond_tokens[:10]}")

# Save
with open(r"D:/WuBuMM_build/music3_tokens_cond.bin", "wb") as f:
    for t in cond_tokens:
        f.write(struct.pack("<i", t))

with open(r"D:/WuBuMM_build/music3_tokens_uncond.bin", "wb") as f:
    for t in uncond_tokens:
        f.write(struct.pack("<i", t))

print("Saved!")
