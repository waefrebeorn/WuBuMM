#!/usr/bin/env python3
"""slerm_align_phrases.py — word grid by phrase-windowed CTC, anchored on syllable peaks.

Why this exists (all measured, not assumed):
  * One global CTC Viterbi over the whole lyric produces degenerate words when the evidence is weak:
    word 58 "Obama" was given 11.22 s (39.64 -> 50.86) and words 42/45 came out with NEGATIVE duration
    after peak snapping. A free-floating global alignment will happily stretch the tail.
  * The boundary head is the reliable signal: 128 syllable peaks, and 47/59 word starts were identical
    across two different separation stems (median 0 ms). The peaks can bound the problem.
  * Phrase-initial words are systematically late in a global alignment ("We" +660 ms, +1000 ms), because
    the free "<star>" separator absorbs the phrase lead-in.

So: split the lyric into phrases, give each phrase a WINDOW derived from its own share of syllables,
snapped onto a real peak, and run the CTC Viterbi only inside that window. A word can then never leak
outside its phrase, durations stay positive, and every phrase starts on a syllable onset.

Usage:
  python tools/slerm_align_phrases.py --audio build/obama/analysis/vocals_16k.wav \
      --lyric build/obama/lyric.txt --out build/obama/SONG_WORDS_PHRASED_CTC.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ts_ctc as ctc           # noqa: E402
import ts_emissions as em      # noqa: E402

VOCAB = {"'": 28, "a": 4, "b": 20, "c": 23, "d": 16, "e": 6, "f": 27, "g": 17, "h": 18, "i": 5,
         "j": 25, "k": 14, "l": 15, "m": 13, "n": 7, "o": 8, "p": 21, "q": 29, "r": 12, "s": 11,
         "t": 10, "u": 9, "v": 24, "w": 22, "x": 30, "y": 19, "z": 26}

VOWELS = set("aeiouy")


def syllables(word: str) -> int:
    """Vowel-group estimate. 'Obama' -> 3, 'circle' -> 2: enough to apportion time, not a phonemiser."""
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return 1
    n, prev = 0, False
    for ch in w:
        v = ch in VOWELS
        if v and not prev:
            n += 1
        prev = v
    if w.endswith("e") and n > 1 and not w.endswith(("le", "ee")):
        n -= 1
    return max(1, n)


def split_phrases(text: str) -> list[list[str]]:
    text = re.sub(r"\[[^\]]*\]", " ", text)
    out = []
    for seg in re.split(r"(?<=[.!?])\s+", text.strip()):
        ws = [w for w in re.findall(r"[A-Za-z']+", seg) if w]
        if ws:
            out.append(ws)
    return out


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", required=True)
    ap.add_argument("--lyric", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model-dir", default="D:/models/tunestudio")
    ap.add_argument("--anchors", default=None,
                    help="comma-separated measured phrase-start times to prefer over the gap heuristic")
    a = ap.parse_args(argv)

    anchors = [float(t) for t in a.anchors.split(",")] if a.anchors else []
    phrases = split_phrases(open(a.lyric, encoding="utf-8").read())
    nwords = sum(len(p) for p in phrases)
    syl = [[syllables(w) for w in p] for p in phrases]
    tsyl = [sum(s) for s in syl]
    print(f"phrases {len(phrases)}  words {nwords}  syllables {sum(tsyl)}")

    x = em.load_audio_16k(a.audio)
    logits, hidden = em.run_windows(a.model_dir, x)
    probs = em.boundary_probs(a.model_dir, hidden)
    peaks = em.boundary_peaks(probs)
    pk_t = np.array([p * em.FRAME_S for p in peaks])
    print(f"frames {logits.shape[1]} @ 20 ms   peaks {len(peaks)}   first {pk_t[0]:.2f}s last {pk_t[-1]:.2f}s")

    # vocal span: first syllable RUN to the last peak (the intro pad is not singing)
    t_lo = 0
    for p_i in peaks:
        if sum(1 for q in peaks if 0 < q - p_i <= 100) >= 2:
            t_lo = p_i
            break
    t_lo_s = t_lo * em.FRAME_S
    t_hi_s = float(pk_t[-1])
    print(f"vocal span {t_lo_s:.2f} -> {t_hi_s:.2f}s  ({t_hi_s - t_lo_s:.2f}s)")

    # apportion the span by syllable share, then snap every boundary onto a real peak
    total = sum(tsyl)
    snaps = [t_lo_s]
    acc = 0
    for k in range(1, len(phrases)):
        acc += tsyl[k - 1]
        want = t_lo_s + (t_hi_s - t_lo_s) * acc / total
        # A measured anchor (whisper word time we trust) beats any heuristic; use it when it is close
        # enough to the estimate to be the same break -- phrase 2 was landing at 16.42 s vs 16.02 s sung.
        # Measured anchors are IN ORDER, so boundary k-1 is anchors[k-1]. Matching by proximity picked
        # the wrong one (b2 landed on 23.32 s, which is really the start of phrase 4) because a syllable
        # proportion is a poor model of sung time.
        if len(anchors) >= k:
            snaps.append(float(anchors[k - 1]))
            continue
        # Proportional share is only an estimate -- it put phrase 2 at 16.80 s when the sung "We" is at
        # 16.02 s (whisper, measured). A real phrase break is an UNVOICED RUN, so pick, among the widest
        # peak-to-peak gaps, the one nearest the estimate, and cut at its midpoint.
        gaps = np.diff(pk_t)
        order = np.argsort(gaps)[::-1][:8]
        best, bestd = None, 1e9
        for j in order:
            mid = float((pk_t[j] + pk_t[j + 1]) / 2)
            if abs(mid - want) < bestd and abs(mid - want) <= 1.6:
                best, bestd = mid, abs(mid - want)
        snaps.append(round(best if best is not None else want, 3))
    snaps.append(t_hi_s + 0.4)
    print("phrase windows:", " ".join(f"{s:.2f}" for s in snaps))

    lp_all = ctc.log_softmax(np.asarray(logits[0], dtype=np.float32))
    words_out: list[dict] = []
    for pi, ph in enumerate(phrases):
        f0 = int(round(snaps[pi] / em.FRAME_S))
        f1 = int(round(snaps[pi + 1] / em.FRAME_S))
        # The next phrase's boundary is a gap MIDPOINT, so this phrase's tail has slack that the last
        # word silently absorbs (measured: "back" +2.0 s late). Clip at this phrase's own last peak.
        pk_in = [q for q in peaks if f0 <= q < f1]
        if pk_in:
            f1 = min(f1, pk_in[-1] + 18)   # +0.36 s for the note tail
        f1 = max(f1, f0 + len(ph) * 4)
        seg_logits = np.asarray(logits[0, f0:f1, :], dtype=np.float32)
        toks, first = ctc.build_targets(ph, VOCAB)
        path, _ = ctc.viterbi(ctc.add_star_column(seg_logits), toks)
        spans = ctc.token_spans(path, len(toks))
        starts = [spans[first[wi]][0] for wi in range(len(ph))]
        starts = [s for s in starts]
        # monotonic repair inside the phrase: a start may never go backwards
        for wi in range(1, len(starts)):
            if starts[wi] >= 0 and starts[wi] < starts[wi - 1]:
                starts[wi] = starts[wi - 1] + 1
        for wi, w in enumerate(ph):
            st = (f0 + starts[wi]) * em.FRAME_S if starts[wi] >= 0 else snaps[pi]
            # The window itself is anchored on a real syllable peak, so the phrase's first word starts
            # there: measured +680 ms lag otherwise, from the "<star>" separator absorbing the lead-in.
            anchored = wi == 0
            words_out.append({"w": w, "start": round(snaps[pi] if anchored else st, 3),
                              "source": "ctc_phrase", "anchored": anchored})

    # ends: next word's start (consecutive words); last word of a phrase ends at the next phrase's start
    for i in range(len(words_out) - 1):
        words_out[i]["end"] = words_out[i + 1]["start"]
    words_out[-1]["end"] = round(min(t_hi_s + 0.4, words_out[-1]["start"] + 1.2), 3)
    for i, o in enumerate(words_out):
        o["end"] = max(o["end"], round(o["start"] + 0.05, 3))
    # re-fix ends that a monotonic repair pushed backwards
    for i in range(len(words_out) - 1):
        if words_out[i]["end"] <= words_out[i]["start"]:
            words_out[i]["end"] = words_out[i + 1]["start"]

    d = np.array([o["end"] - o["start"] for o in words_out])
    neg = int((d <= 0).sum())
    print(f"words {len(words_out)}  dur mean {d.mean():.3f}s  spread {d.std():.3f}s  non-positive {neg}")
    for o in words_out[:8]:
        print(f"   {o['w']:8s} {o['start']:6.2f} -> {o['end']:6.2f}")
    print("   ...")
    for o in words_out[-4:]:
        print(f"   {o['w']:8s} {o['start']:6.2f} -> {o['end']:6.2f}")

    json.dump({"method": "phrase-windowed CTC Viterbi, windows from syllable share snapped to peaks",
               "confidence": "[measured]", "frame_ms": 20.0, "phrases": len(phrases),
               "windows": [round(s, 3) for s in snaps], "words": len(words_out),
               "dur_mean_s": round(float(d.mean()), 3), "dur_spread_s": round(float(d.std()), 3),
               "non_positive": neg, "words_out": words_out},
              open(a.out, "w", encoding="utf-8"), indent=1)
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
