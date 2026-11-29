#!/usr/bin/env python3
"""forced_align.py — word times for a KNOWN transcript, by CTC forced alignment.

Why not ASR: faster-whisper (base.en) returned 5 nonsense lines on the Obama lead stem. Sung,
doubled, Suno-processed vocals are out of distribution for an ASR model. But we are not
transcribing — we already have the printed lyric. So we align known text to the audio, which is a
different and much easier problem: wav2vec2 emissions + a Viterbi pass constrained to the exact
token sequence.

This produces the left-hand side of the SlopCannon word-sync law:
  SONG_WORDS.json  <- this tool (song stem + printed lyric)
  TAKE_WORDS.json  <- the same tool on the take's own generated audio (the take's transcript may be
                      approximate; use whisper there if the words differ from the lyric)
then offset = take_word - song_word, per word, and the picture is warped to close it.

Usage:
  python tools/forced_align.py --audio track_lead.wav --text lyric.txt --out SONG_WORDS.json \
      [--model base960h|large960h] [--device cpu|cuda]

Output: {"audio":..., "model":..., "words":[{"w":..,"start":..,"end":..,"score":..}], "units":[...]}
Times in seconds, 3 dp. `score` is the mean per-token log-prob over the word (alignment confidence).
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

BUNDLES = {
    "base960h": "WAV2VEC2_ASR_BASE_960H",
    "large960h": "WAV2VEC2_ASR_LARGE_960H",
}
LABELS = list("-|abcdefghijklmnopqrstuvwxyz'")   # 960h bundle labels, index 0 = blank "-"
WORDSEP = "|"


def load_audio_16k(path: str):
    import torch
    import torchaudio
    wav, sr = torchaudio.load(path)
    if wav.shape[0] > 1:
        wav = wav.mean(0, keepdim=True)
    if sr != 16000:
        wav = torchaudio.functional.resample(wav, sr, 16000)
    return wav.squeeze(0)


def words_from_text(text: str) -> list[str]:
    text = re.sub(r"\[[^\]]*\]", " ", text)          # drop [Verse 1] markers
    text = text.lower()
    text = text.replace("’", "'").replace("‘", "'")
    raw = re.findall(r"[a-z']+", text)
    out = []
    for w in raw:
        w = w.strip("'")
        if w:
            out.append(w)
    return out


def tokenize(words: list[str]) -> tuple[list[int], list[tuple[str, int, int]]]:
    """Return (token ids, per-word [word, first_tok_idx, last_tok_idx]) over the *joined* sequence."""
    seq: list[int] = []
    spans = []
    for wi, w in enumerate(words):
        if wi:
            seq.append(LABELS.index(WORDSEP))
        first = len(seq)
        for ch in w:
            seq.append(LABELS.index(ch))
        spans.append((w, first, len(seq) - 1))
    return seq, spans


def align(audio: str, text: str, model_key: str, device: str) -> dict:
    import torch
    import torchaudio
    from torchaudio.pipelines import WAV2VEC2_ASR_BASE_960H, WAV2VEC2_ASR_LARGE_960H
    bundle = {"base960h": WAV2VEC2_ASR_BASE_960H, "large960h": WAV2VEC2_ASR_LARGE_960H}[model_key]

    wav = load_audio_16k(audio)
    model = bundle.get_model().to(device).eval()
    with torch.inference_mode():
        emissions, _ = model(wav.unsqueeze(0).to(device))
        log_probs = torch.log_softmax(emissions, dim=-1)          # (1, T, C)

    words = words_from_text(text)
    seq, spans = tokenize(words)
    targets = torch.tensor([seq], dtype=torch.int32, device=device)
    aligned, scores = torchaudio.functional.forced_align(log_probs, targets, blank=0)
    spans_out = torchaudio.functional.merge_tokens(aligned[0], scores[0].exp())

    frame_ratio = wav.shape[0] / 16000 / log_probs.shape[1]        # seconds per frame
    tok_times = [(s.start * frame_ratio, s.end * frame_ratio, float(s.score)) for s in spans_out]

    out_words = []
    for (w, first, last) in spans:
        if first >= len(tok_times):
            continue
        t0 = tok_times[first][0]
        t1 = tok_times[min(last, len(tok_times) - 1)][1]
        sc = sum(tok_times[i][2] for i in range(first, min(last + 1, len(tok_times)))) / max(1, last - first + 1)
        out_words.append({"w": w, "start": round(t0, 3), "end": round(t1, 3), "score": round(sc, 4)})

    return {"audio": str(Path(audio).resolve()), "model": model_key,
            "duration_s": round(wav.shape[0] / 16000, 3),
            "words": out_words,
            "units": [{"tok": s.token, "start": round(s.start * frame_ratio, 3),
                       "end": round(s.end * frame_ratio, 3)} for s in spans_out]}


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="base960h", choices=sorted(BUNDLES))
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args(argv)

    text = Path(a.text).read_text(encoding="utf-8")
    res = align(a.audio, text, a.model, a.device)
    Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    ws = res["words"]
    if not ws:
        print("FAIL no words aligned")
        return 1
    span = ws[-1]["end"] - ws[0]["start"]
    mono = all(ws[i]["start"] <= ws[i + 1]["start"] for i in range(len(ws) - 1))
    print(f"{len(ws)} words, first {ws[0]['w']}@{ws[0]['start']:.2f}s last {ws[-1]['w']}@{ws[-1]['end']:.2f}s "
          f"span {span:.2f}s monotonic={mono} mean_score={sum(w['score'] for w in ws)/len(ws):.3f}")
    for w in ws[:6]:
        print(f"  {w['start']:6.2f}-{w['end']:6.2f}  {w['w']}  ({w['score']:.2f})")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
