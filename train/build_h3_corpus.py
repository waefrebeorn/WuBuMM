#!/usr/bin/env python
"""
build_h3_corpus.py — Video-side D1 corpus: H3-prompt-format training rows.

The video student LLM replaces the Qwen3-VL text encoder in our C11 H3 engine.
Its job: consume structured video prompts -> produce conditioning hidden states.

Sources (real, verified live):
  - wchai/Video-Detailed-Caption (VDC): camera_caption + short_caption +
    background_caption + main_object_caption + detailed_caption per clip.
    These map DIRECTLY onto H3's prompt structure (scene/subject/camera/motion/sound).
  - TencentARC/MiraData (475K rows): structured long captions for long-video gen.
  - fal.ai/RunDiffusion/Reddit H3 prompt guides: canonical H3 structure =
    scene -> subject+action -> camera behavior -> style -> sound design.

Output: E:/WuBuMM/build/corpus/h3_gkd.jsonl  {"messages":[user, assistant]} rows.
"""
import os, sys, json, random

os.environ.setdefault("HF_HOME", "E:/WuBuMM/build/hf_cache")
OUT = "E:/WuBuMM/build/corpus/h3_gkd.jsonl"
os.makedirs(os.path.dirname(OUT), exist_ok=True)
N_TARGET = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
random.seed(42)

from datasets import load_dataset
from transformers import AutoTokenizer
TOK = AutoTokenizer.from_pretrained("E:/WuBuMM/weights/Qwen3-0.6B")

STYLE = ["cinematic", "hand-drawn animation", "photorealistic", "retro film grain",
         "hyperreal slow motion", "documentary style"]
SOUND = ["ambient city noise with distant traffic",
         "natural diegetic sound: footsteps on gravel and wind",
         "soft rain against glass with a warm room tone",
         "a single sustained cello note under environmental ambience",
         "crowd murmur and clinking glasses"]

def h3_prompt(cam, short, bg, obj, det):
    """Assemble an H3-structured prompt from VDC caption fields."""
    return (
        f"Style: {random.choice(STYLE)}. "
        f"Scene: {bg} "
        f"Subject: {obj} "
        f"Action & motion: {short} "
        f"Camera: {cam} "
        f"Sound: {random.choice(SOUND)}."
    )

rows = []
print("[corpus] loading VDC captions...", flush=True)
vdc = load_dataset("wchai/Video-Detailed-Caption", split="VDC_captions", streaming=True)

n = 0
for r in vdc:
    if n >= N_TARGET:
        break
    cam = r.get("camera_caption") or ""
    short = r.get("short_caption") or ""
    bg = r.get("background_caption") or ""
    obj = r.get("main_object_caption") or ""
    det = r.get("detailed_caption") or ""
    if not (cam and short):
        continue
    prompt = h3_prompt(cam, short, bg, obj, det)
    if len(TOK(prompt)["input_ids"]) > 700:
        continue
    msgs = {
        "messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": "[understood] rendering sequence."},
        ]
    }
    rows.append(msgs)
    n += 1
    if n % 2000 == 0:
        print(f"[corpus] {n} h3 rows", flush=True)

with open(OUT, "w", encoding="utf-8") as f:
    for row in rows:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
print(f"[corpus] DONE: {len(rows)} rows -> {OUT}", flush=True)
