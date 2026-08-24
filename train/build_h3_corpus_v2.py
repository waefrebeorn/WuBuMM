#!/usr/bin/env python
"""
build_h3_corpus_v2.py — H3 corpus v2 from MiraData 9K CSV (local, no video downloads).
Maps short/dense/background/object/style/camera captions onto H3 prompt structure.
"""
import os, sys, json, random, csv
os.environ.setdefault("HF_HOME", "E:/WuBuMM/build/hf_cache")
CSV_IN = "E:/WuBuMM/build/corpus/miradata_v1_9k.csv"
OUT = "E:/WuBuMM/build/corpus/h3_gkd.jsonl"
random.seed(42)

from transformers import AutoTokenizer
TOK = AutoTokenizer.from_pretrained("E:/WuBuMM/weights/Qwen3-0.6B")

STYLE = ["cinematic", "hand-drawn animation", "photorealistic", "retro film grain",
         "hyperreal slow motion", "documentary style", "music-video styling"]
SOUND = ["ambient city noise with distant traffic",
         "natural diegetic sound: footsteps and wind",
         "soft rain against glass with a warm room tone",
         "a single sustained cello note under environmental ambience",
         "crowd murmur and clinking glasses",
         "deep bass pulses synced to the cuts"]

rows = []
with open(CSV_IN, newline="", encoding="utf-8", errors="replace") as f:
    rdr = csv.DictReader(f)
    for r in rdr:
        cam = (r.get("camera_caption") or "").strip()
        dense = (r.get("dense_caption") or "").strip()
        bg = (r.get("background_caption") or "").strip()
        obj = (r.get("main_object_caption") or "").strip()
        sty = (r.get("style_caption") or "").strip()
        short = (r.get("short_caption") or "").strip()
        if not (cam and short):
            continue
        style_txt = sty if len(sty) > 20 else random.choice(STYLE)
        prompt = (
            f"Style: {style_txt[:200]} "
            f"Scene: {bg[:300]} "
            f"Subject: {obj[:250]} "
            f"Action & motion: {short[:200]} {dense[:300]} "
            f"Camera: {cam[:200]} "
            f"Sound: {random.choice(SOUND)}."
        )
        ntok = len(TOK(prompt)["input_ids"])
        if ntok > 700 or ntok < 40:
            continue
        rows.append({"messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": "[understood] rendering sequence."},
        ]})

random.shuffle(rows)
with open(OUT, "w", encoding="utf-8") as f:
    for row in rows:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
print(f"DONE: {len(rows)} h3 rows -> {OUT}")