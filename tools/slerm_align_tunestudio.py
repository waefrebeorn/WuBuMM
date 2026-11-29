#!/usr/bin/env python3
"""slerm_align_tunestudio.py — known-lyric word grid from a sung vocal (Tune Studio aligner).

This is the Stage-1 measurement tool: given a vocal stem and the printed lyric, produce per-word times
from a model trained on sung lyrics, then report the numbers that decide whether the grid is usable:

  * placed-word duration spread  (the same metric the onset snapper reports, for direct comparison)
  * agreement with the whisper-confident head of the lyric (independent cross-check)

Output shape matches the other grids: {"words": [{w,start,end,...}]}.

Usage:
  python tools/slerm_align_tunestudio.py --audio build/obama/analysis/vocals_16k.wav \
      --lyric build/obama/lyric.txt --out build/obama/SONG_WORDS_TUNESTUDIO.json \
      [--expect build/obama/TAKE_words_vocal_whisper_small.json]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ts_ctc as ctc            # noqa: E402
import ts_emissions as em       # noqa: E402

VOCAB = {"'": 28, "a": 4, "b": 20, "c": 23, "d": 16, "e": 6, "f": 27, "g": 17, "h": 18, "i": 5,
         "j": 25, "k": 14, "l": 15, "m": 13, "n": 7, "o": 8, "p": 21, "q": 29, "r": 12, "s": 11,
         "t": 10, "u": 9, "v": 24, "w": 22, "x": 30, "y": 19, "z": 26}


def lyric_words(text: str) -> list[str]:
    text = re.sub(r"\[[^\]]*\]", " ", text)
    return [w for w in re.findall(r"[A-Za-z']+", text) if w]


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", required=True)
    ap.add_argument("--lyric", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model-dir", default="D:/models/tunestudio")
    ap.add_argument("--expect", default=None, help="json with [{w,s,e}] spots for a cross-check")
    a = ap.parse_args(argv)

    words = lyric_words(open(a.lyric, encoding="utf-8").read())
    x = em.load_audio_16k(a.audio)
    logits, hidden = em.run_windows(a.model_dir, x)
    print(f"audio {len(x)/16000:.2f}s  frames {logits.shape[1]} @ {em.FRAME_S*1000:.0f} ms  words {len(words)}")

    lg = np.asarray(logits[0], dtype=np.float32)

    # The intro is vocal-ish pad, so a free CTC alignment will happily park the first words in it
    # (measured: word 1 landed at 0.34 s when the sung line starts at 13.8 s). Trim to the first frame
    # that looks like a syllable RUN -- an isolated boundary peak does not count, a peak with two more
    # peaks within 2 s does.
    probs = em.boundary_probs(a.model_dir, hidden)
    peaks = em.boundary_peaks(probs)
    t0 = 0
    for p_i in peaks:
        if sum(1 for q in peaks if 0 < q - p_i <= 100) >= 2:
            t0 = p_i
            break
    if t0:
        print(f"trimming to first syllable run at {t0*em.FRAME_S:.2f}s (dropped {t0} frames)")
        lg = lg[t0:, :]
    off = t0 * em.FRAME_S

    logp = ctc.add_star_column(lg)
    toks, word_first = ctc.build_targets(words, VOCAB)
    print(f"target tokens {len(toks)} (letters + {len(words)-1} stars)")
    path, score = ctc.viterbi(logp, toks)
    spans = ctc.token_spans(path, len(toks))

    # word start = first frame of its first token; word end = next word's start (consecutive words)
    starts = []
    for wi in range(len(words)):
        s = spans[word_first[wi]][0]
        starts.append(None if s < 0 else s * em.FRAME_S + off)
    lasts = []
    for wi in range(len(words)):
        end_tok = (word_first[wi + 1] - 2) if wi + 1 < len(words) else len(toks) - 1
        e = spans[end_tok][1]
        lasts.append(None if e < 0 else (e + 1) * em.FRAME_S + off)

    out = []
    for wi, w in enumerate(words):
        st = starts[wi]
        en = starts[wi + 1] if wi + 1 < len(words) and starts[wi + 1] is not None else None
        if en is None:
            en = lasts[wi]
        out.append({"w": w, "start": None if st is None else round(st, 3),
                    "end": None if en is None else round(en, 3), "source": "aligned"})

    # Vendor-documented refinement (model card): move each aligned start onto a syllable-start peak
    # >= 0.3 within +/-0.3 s, one peak per syllable, in order. Without it, phrase-initial words are
    # systematically late -- measured "We" at phrase starts +680 ms and +1020 ms.
    pk_t = [q * em.FRAME_S for q in peaks]
    used: set[int] = set()
    prev = -1.0
    snapped = 0
    for o in out:
        if o["start"] is None:
            continue
        cands = [(abs(t - o["start"]), j) for j, t in enumerate(pk_t)
                 if abs(t - o["start"]) <= 0.30 and j not in used and t >= prev]
        if cands:
            _, j = min(cands)
            used.add(j)
            if abs(pk_t[j] - o["start"]) > 0.001:
                snapped += 1
            o["start"] = round(pk_t[j], 3)
            prev = pk_t[j]
        else:
            prev = o["start"]
        o["snapped"] = True
    for wi in range(len(out) - 1):
        if out[wi + 1]["start"] is not None:
            out[wi]["end"] = out[wi + 1]["start"]
    if out and out[-1]["start"] is not None:
        out[-1]["end"] = round(max(out[-1]["end"] or 0, out[-1]["start"] + 0.35), 3)
    print(f"snapped {snapped}/{len(out)} word starts onto syllable peaks")

    placed = [o for o in out if o["start"] is not None and o["end"] is not None]
    d = np.array([o["end"] - o["start"] for o in placed])
    print(f"placed {len(placed)}/{len(out)}  dur mean {d.mean():.3f}s  spread {d.std():.3f}s")

    res = {"method": "tunestudio sung aligner, star-augmented CTC Viterbi", "confidence": "[measured]",
           "frame_ms": em.FRAME_S * 1000, "trim_s": round(off, 2), "words": len(out), "placed": len(placed),
           "dur_mean_s": round(float(d.mean()), 3), "dur_spread_s": round(float(d.std()), 3), "snapped_words": snapped,
           "score": float(score.max()), "words_out": out}

    if a.expect:
        exp = json.load(open(a.expect, encoding="utf-8"))["words"]
        pairs, used = [], set()
        for e in exp:
            for oi, o in enumerate(out):
                if oi in used or o["start"] is None:
                    continue
                if o["w"].lower() == e["w"].lower():
                    used.add(oi)
                    pairs.append((e["w"], e["s"], o["start"]))
                    break
        if pairs:
            diffs = np.array([abs(s - e) for _, e, s in pairs])
            res["cross_check"] = {"n": len(pairs), "mean_abs_s": round(float(diffs.mean()), 3),
                                  "max_abs_s": round(float(diffs.max()), 3),
                                  "pairs": [{"w": w, "expect": e, "got": g} for w, e, g in pairs[:15]]}
            print(f"cross-check vs {len(pairs)} expected words: mean |diff| {diffs.mean()*1000:.0f} ms, "
                  f"max {diffs.max()*1000:.0f} ms")
            for w, e, g in pairs[:6]:
                print(f"   {w:8s} expect {e:.2f}  got {g:.2f}  d {1000*(g-e):+.0f} ms")

    json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1)
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
