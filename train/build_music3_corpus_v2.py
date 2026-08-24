#!/usr/bin/env python
"""
build_music3_corpus_v2.py — SCALE corpus: LP-MusicCaps-MTT (ungated, ~55K tracks x
4 caption styles) + MusicCaps (5.5K) + Genius tagged lyrics.

Row = Music3 contract: structured caption (3 headings) + [tagged] lyrics.
Caption sources are real LLM-written captions (LP-MC) mapped into the Music3 schema;
lyrics from Genius cleaned (section-tagged).
"""
import os, sys, json, random, itertools

os.environ.setdefault("HF_HOME", "E:/WuBuMM/build/hf_cache")
OUT = "E:/WuBuMM/build/corpus/music3_gkd.jsonl"   # overwrite with the bigger set
random.seed(42)
N_TARGET = int(sys.argv[1]) if len(sys.argv) > 1 else 30000

from datasets import load_dataset
from transformers import AutoTokenizer
TOK = AutoTokenizer.from_pretrained("E:/WuBuMM/weights/Qwen3-0.6B")

GENRES = ["Contemporary R&B / Lo-fi Hip Hop", "Indie Folk", "Synthwave", "Classic Rock",
          "Trap", "Bossa Nova", "Gospel Soul", "Ambient Electronic", "Country Ballad",
          "Drum and Bass", "Mandopop / EDM", "Disco / Funk Pop"]
VOCALS = [
    "Singer A (Female), a warm mezzo-soprano with a breathy low register",
    "Singer A (Male), a clear baritone with intimate close-mic presence",
    "Singer A (Female), a bright youthful soprano that cuts through dense arrangements",
    "Singer A (Male), a raspy tenor with raw emotional delivery",
    "Instrumental — lead melodic role carried by the primary instrument named in Arrangement",
]
IMAGERY = ["late-night city drives under streetlights", "a dim room with rain on the window",
           "a rooftop countdown at midnight", "sunlight through pine trees on a quiet morning",
           "a crowded dance floor at 2am", "an empty cathedral at dawn"]

def structured_caption(caption_text, tags):
    """Map an LP-MusicCaps caption + tags into Music3's 3-heading schema."""
    g = random.choice(GENRES)
    bpm = random.choice([72, 80, 90, 100, 110, 122, 128, 140])
    voc = random.choice(VOCALS)
    img = random.choice(IMAGERY)
    tag_s = ", ".join(tags[:6]) if isinstance(tags, list) else str(tags)[:120]
    return (
        "**Basic Attributes:** bpm is %d. %s.\n\n"
        "**Global Emotional Progression:** %s The emotional arc develops across sections "
        "and resolves gently by the outro.\n\n"
        "**Application Scenarios & Imagery:** %s.\n\n"
        "**Sonics & Production Profile:** Balanced mix, controlled dynamics; core palette: %s.\n\n"
        "**Vocal Gender & Timbre:** %s.\n\n"
        "**Vocal Style:** Restrained in verses, open and dynamic in choruses.\n\n"
        "**Arrangement:** Elements enter progressively following the lyric section tags; "
        "%s carry the harmonic foundation."
    ) % (bpm, g, caption_text[:280], img, tag_s, voc, tag_s)

def clean_lyrics(text, max_lines=40):
    keep = []
    for ln in text.splitlines():
        s = ln.strip()
        if not s:
            continue
        if s.startswith("[") and "]" in s[:30]:
            keep.append(s[:s.index("]") + 1].lower())
        elif len(s) > 2 and not s.lower().startswith(("more", "lyrics", "embed", "you may also")):
            keep.append(s)
        if sum(1 for k in keep if not k.startswith("[")) >= max_lines:
            break
    return "\n".join(keep)

rows = []

# ---- source 1: LP-MusicCaps-MTT (main volume) ----
print("[corpus] streaming LP-MusicCaps-MTT...", flush=True)
lp = load_dataset("seungheondoh/LP-MusicCaps-MTT", split="train", streaming=True)

# genius lyric iterator (cycle over cached local file later; stream once here)
print("[corpus] caching genius lyrics sample...", flush=True)
gl = load_dataset("theelderemo/genius-lyrics-cleaned", split="train", streaming=True)
lyr_cache = []
for r in itertools.islice(gl, 4000):
    t = r.get("lyrics") or ""
    if "[" in t and "]" in t and len(t) > 400:
        c = clean_lyrics(t)
        if c.count("\n") > 8:
            lyr_cache.append(c)
print(f"[corpus] lyric cache: {len(lyr_cache)}", flush=True)
random.shuffle(lyr_cache)
lyr_cycle = itertools.cycle(lyr_cache)

n = 0
for r in lp:
    if n >= N_TARGET:
        break
    # pick whichever caption variant is non-empty, rotate through all four
    caps = [r.get(k) or "" for k in ("caption_writing", "caption_summary",
                                     "caption_paraphrase", "caption_attribute_prediction")]
    cap = next((c for c in caps if len(c) > 40), None)
    if cap is None:
        continue
    tags = r.get("pseudo_attribute") or []
    if not isinstance(tags, list):
        try:
            tags = eval(str(tags))
        except Exception:
            tags = []
    try:
        lyr = next(lyr_cycle)
    except StopIteration:
        break
    prompt = structured_caption(cap, tags) + "\n\n[LYRICS]\n" + lyr
    if len(TOK(prompt)["input_ids"]) > 900:
        continue
    rows.append({"messages": [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": "[understood] generating arrangement."},
    ]})
    n += 1
    if n % 5000 == 0:
        print(f"[corpus] {n}", flush=True)

# ---- source 2: MusicCaps originals (quality anchor) ----
print("[corpus] adding MusicCaps anchors...", flush=True)
mc = load_dataset("google/MusicCaps", split="train")
for r in mc:
    if n >= N_TARGET:
        break
    prompt = structured_caption(r["caption"], r["aspect_list"]) + \
             "\n\n[LYRICS]\n[instrumental]"
    if len(TOK(prompt)["input_ids"]) > 900:
        continue
    rows.append({"messages": [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": "[understood] generating arrangement."},
    ]})
    n += 1

with open(OUT, "w", encoding="utf-8") as f:
    for row in rows:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
print(f"[corpus] DONE: {len(rows)} -> {OUT}", flush=True)