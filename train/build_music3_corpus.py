#!/usr/bin/env python
"""
build_music3_corpus.py — Build the D1 GKD training corpus from REAL generation-need data.

The student LLM replaces the 8B Global LLM, whose ONLY job is to consume Music3-format
inputs and produce conditioning hidden states. So the corpus must BE Music3-format inputs:

  Row format (matches official MiniMax Music3 API + prompting guide):
    user:  <structured caption — Global Metadata / Vocal Details / Arrangement>
           + tagged lyrics ([intro][verse][chorus][bridge][outro])
    assistant: (short acknowledgment/completion — GKD trains on assistant tokens)

Sources (all real, cited):
  - google/MusicCaps (5,521 musician-written aspect lists + captions) -> caption seeds
  - theelderemo/genius-lyrics-cleaned (3.1M lyrics WITH [Verse]/[Chorus] tags) -> lyric bodies
  - Official Music3 prompting guide structure for caption scaffolding

Output: E:/WuBuMM/build/corpus/music3_gkd.jsonl with {"messages": [...]} rows.
"""
import os, sys, json, random, itertools

os.environ.setdefault("HF_HOME", "E:/WuBuMM/build/hf_cache")
OUT = "E:/WuBuMM/build/corpus/music3_gkd.jsonl"
os.makedirs(os.path.dirname(OUT), exist_ok=True)
random.seed(42)
N_TARGET = int(sys.argv[1]) if len(sys.argv) > 1 else 20000

from datasets import load_dataset
from transformers import AutoTokenizer

TOK = AutoTokenizer.from_pretrained("E:/WuBuMM/weights/Qwen3-0.6B")

GENRES = ["Disco / Funk Pop", "Contemporary R&B / Lo-fi Hip Hop", "Indie Folk",
          "Synthwave", "Classic Rock", "Trap", "Bossa Nova", "Gospel Soul",
          "Ambient Electronic", "Country Ballad", "Drum and Bass", "Mandopop / EDM"]
TEMPOS = [72, 80, 90, 100, 110, 122, 128, 140]
KEYS = ["C", "G", "D", "A", "E", "F", "Bb", "Eb", "A minor", "E minor"]
VOCALS = [
    "Singer A (Female), a warm mezzo-soprano with a breathy low register",
    "Singer A (Male), a clear baritone with intimate close-mic presence",
    "Singer A (Female), a bright youthful soprano that cuts through dense arrangements",
    "Singer A (Male), a raspy tenor with raw emotional delivery",
]
IMAGERY = [
    "late-night city drives under streetlights",
    "a dim room with rain on the window",
    "a rooftop countdown at midnight",
    "sunlight through pine trees on a quiet morning",
    "a crowded dance floor at 2am",
]

def caption_from_musiccaps(aspects):
    """Turn MusicCaps aspects into a structured Music3 caption (3 headings)."""
    g = random.choice(GENRES); bpm = random.choice(TEMPOS)
    key = random.choice(KEYS); voc = random.choice(VOCALS); img = random.choice(IMAGERY)
    asp = ", ".join(aspects[:8]) if isinstance(aspects, list) else str(aspects)[:200]
    return (
        "**Basic Attributes:** bpm is %d. key is %s. %s.\n\n"
        "**Global Emotional Progression:** The piece opens with %s, develops through the "
        "verses with restrained delivery, swells in the choruses as instrumentation "
        "thickens, then resolves gently into the outro.\n\n"
        "**Application Scenarios & Imagery:** %s.\n\n"
        "**Sonics & Production Profile:** Balanced mix with controlled dynamics; "
        "%s.\n\n"
        "**Vocal Gender & Timbre:** %s.\n\n"
        "**Vocal Style:** Soft and close-miked in verses, belted and open in choruses.\n\n"
        "**Harmony/Backing Vocals:** Stacked harmonies appear in choruses only.\n\n"
        "**Arrangement:** Core elements: %s. Sections enter progressively per the lyric tags."
    ) % (bpm, key, g, img.lower(), img, asp, voc, asp)

def clean_lyrics(text, max_lines=40):
    """Keep section tags + lines; drop metadata noise."""
    keep = []
    for ln in text.splitlines():
        s = ln.strip()
        if not s:
            continue
        if s.startswith("[") and "]" in s[:30]:
            tag = s[:s.index("]") + 1].lower()
            keep.append(tag)
        elif len(s) > 2 and not s.startswith(("More", "Lyrics", "Embed", "You may also")):
            keep.append(s)
        if sum(1 for k in keep if not k.startswith("[")) >= max_lines:
            break
    return "\n".join(keep)

rows = []
print("[corpus] loading MusicCaps...", flush=True)
mc = load_dataset("google/MusicCaps", split="train")

print("[corpus] streaming genius-lyrics-cleaned...", flush=True)
gl = load_dataset("theelderemo/genius-lyrics-cleaned", split="train", streaming=True)
lyr_iter = itertools.cycle([])  # placeholder; stream below

def lyric_stream():
    for r in gl:
        t = r.get("lyrics") or ""
        if "[" in t and "]" in t and len(t) > 400:
            yield clean_lyrics(t)

lyr = lyric_stream()

n = 0
mc_list = list(mc)
while n < N_TARGET:
    r = mc_list[n % len(mc_list)]
    try:
        lyr_text = next(lyr)
    except StopIteration:
        break
    cap = caption_from_musiccaps(r["aspect_list"])
    # Music3 contract: every tag on its own line, lyrics carry the words
    prompt = cap + "\n\n[LYRICS]\n" + lyr_text
    msgs = {
        "messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": "[understood] generating arrangement."},
        ]
    }
    # sanity: tokenize within student context
    ntok = len(TOK(msgs["messages"][0]["content"])["input_ids"])
    if ntok > 900:
        continue
    rows.append(msgs)
    n += 1
    if n % 2000 == 0:
        print(f"[corpus] {n} rows built", flush=True)

with open(OUT, "w", encoding="utf-8") as f:
    for row in rows:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
print(f"[corpus] DONE: {len(rows)} rows -> {OUT}", flush=True)
