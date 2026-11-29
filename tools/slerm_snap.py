#!/usr/bin/env python3
"""slerm_snap.py — word grid from onsets, for sung vocals no ASR model can hear.

Stage 1 of the SlopCannon slerm, the part forced alignment cannot do: the Obama stem's sung vocal is
outside wav2vec2/whisper's distribution past the first phrase (measured: 59 words aligned at mean token
score 0.102, absurd 0.04 s durations). But we do not need to *hear* the words — we already know them.
We need their boundaries, and the onsets give those.

Method (deliberately dumb and measurable, no model):
  1. Peak-pick the SuperFlux ODF (c11_superflux output) with a local-max + adaptive-threshold rule.
  2. Restrict to voiced spans from c11_voice (curve.json `voiced` per 10 ms frame).
  3. Distribute the known words over the surviving onsets by syllable count: each word claims the span
     between the onsets nearest its proportional position. Syllables are a cheap vowel-group count,
     which is enough to stop a one-syllable word claiming a four-onset run.
  4. Emit word times + a per-word confidence (spacing regularity + ODF strength at the chosen peak).

Output is `[inferred]` by the timeline rules unless the residual regularity test passes; the tool never
calls its own output `[confirmed]`.

Usage:
  python tools/slerm_snap.py --odf onsets/odf_flux_raw.txt --curve curve.json \
      --lyric lyric.txt --duration 59.906 --out SONG_WORDS_SNAPPED.json
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys


def read_odf(path: str) -> list[float]:
    with open(path, encoding="utf-8") as f:
        return [float(x) for x in f if x.strip()]


def pick_peaks(odf: list[float], min_gap: int, rel_thr: float) -> list[tuple[int, float]]:
    """Local maximum with a floor of rel_thr * p95 and a minimum frame gap."""
    srt = sorted(odf)
    p95 = srt[int(0.95 * (len(srt) - 1))]
    floor = rel_thr * (p95 if p95 > 0 else 1.0)
    peaks: list[tuple[int, float]] = []
    for i in range(1, len(odf) - 1):
        v = odf[i]
        if v < floor:
            continue
        if v >= odf[i - 1] and v > odf[i + 1]:
            if peaks and i - peaks[-1][0] < min_gap:
                if v > peaks[-1][1]:
                    peaks[-1] = (i, v)
                continue
            peaks.append((i, v))
    return peaks


def syllables(word: str) -> int:
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return 1
    groups = re.findall(r"[aeiouy]+", w)
    n = len(groups)
    if w.endswith("e") and n > 1 and not w.endswith(("le", "ee", "ye")):
        n -= 1
    return max(1, n)


def voiced_spans(curve_path: str, hop_s: float) -> list[tuple[float, float]]:
    d = json.load(open(curve_path, encoding="utf-8"))
    frames = d["frames"]
    spans, start = [], None
    for fr in frames:
        if fr["voiced"] and start is None:
            start = fr["t"]
        elif not fr["voiced"] and start is not None:
            spans.append((start, fr["t"]))
            start = None
    if start is not None:
        spans.append((start, frames[-1]["t"] + hop_s))
    # merge spans separated by < 120 ms (breath, not a rest)
    merged = []
    for s in spans:
        if merged and s[0] - merged[-1][1] < 0.30:
            merged[-1] = (merged[-1][0], s[1])
        else:
            merged.append(list(s))
    return [(a, b) for a, b in merged]


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--odf", required=True)
    ap.add_argument("--curve", required=True)
    ap.add_argument("--lyric", required=True)
    ap.add_argument("--duration", type=float, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rel-thr", type=float, default=0.30)
    ap.add_argument("--whisper-prefix", default=None,
                    help="word-timestamp json whose leading words match the lyric head; those words"
                         " get measured times and only the tail is snapped")
    ap.add_argument("--no-voice-gate", action="store_true",
                    help="skip c11_voice edge filtering; the ODF is already onset-based")
    a = ap.parse_args(argv)

    odf = read_odf(a.odf)
    frame_s = a.duration / len(odf)
    spans = voiced_spans(a.curve, 0.01)
    peaks = pick_peaks(odf, min_gap=max(1, int(0.045 / frame_s)), rel_thr=a.rel_thr)

    # Keep a peak if any voiced frame sits within +/-150 ms of it. Requiring containment inside a
    # *span* threw away most of the song: c11_voice's gate emits fragments (spans of 20 ms) on the
    # separated vocal, so 368 raw peaks collapsed to 195 and the grid finished at 26 s instead of 57 s.
    import json as _json
    _fr = _json.load(open(a.curve, encoding="utf-8"))["frames"]
    text = open(a.lyric, encoding="utf-8").read()
    _v = [1 if f["voiced"] else 0 for f in _fr]
    _win = max(1, int(0.15 / frame_s))
    _near = []
    for idx, _ in enumerate(_v):
        if _v[idx]:
            _near.extend(range(max(0, idx - _win), min(len(_v), idx + _win + 1)))
    _near = set(_near)
    if not a.no_voice_gate:
        peaks = [(i, v) for (i, v) in peaks if i in _near]

    text = open(a.lyric, encoding="utf-8").read()
    words = re.findall(r"[A-Za-z']+", re.sub(r"\[[^\]]*\]", " ", text))
    total_syl = sum(syllables(w) for w in words)

    if not peaks or not words:
        print("FAIL: no peaks or no words", file=sys.stderr)
        return 1


    # ---- hybrid grid: measured head, snapped tail -------------------------------------------------
    # Whisper hears the first 13 words of this vocal (13.92 -> 19.88 s, probabilities > 0.5) and nothing
    # after. So the head is MEASURED and the tail is INFERRED — two different claims, kept separate in
    # the output instead of being blended into one fake precision.
    if a.whisper_prefix:
        wsrc = json.load(open(a.whisper_prefix, encoding="utf-8"))["words"]
        norm = lambda x: re.sub(r"[^a-z']", "", x.lower())
        k = 0
        while k < min(len(wsrc), len(words)) and norm(wsrc[k]["w"]) == norm(words[k]):
            k += 1
        if k < 3:
            print(f"FAIL: whisper prefix matched only {k} words", file=sys.stderr)
            return 2
        head = [{"w": words[i], "syl": syllables(words[i]), "start": round(wsrc[i]["s"], 3),
                 "end": round(wsrc[i]["e"], 3), "placed": True, "source": "measured"}
                for i in range(k)]
        tail_words = words[k:]
        t_from = wsrc[k - 1]["e"]
        pool = [(i, v) for (i, v) in peaks if i * frame_s >= t_from]
        total_syl = sum(syllables(w) for w in tail_words)
        pps = len(pool) / max(1, total_syl)
        tail, ci, gaps = [], 0, []
        for w in tail_words:
            if ci >= len(pool):
                tail.append({"w": w, "syl": syllables(w), "start": None, "end": None,
                             "placed": False, "source": "interpolated"})
                continue
            tail.append({"w": w, "syl": syllables(w), "start": round(pool[ci][0] * frame_s, 3),
                         "end": None, "odf": round(pool[ci][1], 3), "placed": True,
                         "source": "snapped"})
            ci = min(ci + max(1, int(round(syllables(w) * pps))), len(pool))
        out = head + tail
        for i, o in enumerate(out[:-1]):
            o["end"] = out[i + 1]["start"]
        if out[-1].get("start") is not None:
            out[-1]["end"] = round(min(a.duration, out[-1]["start"] + 0.6), 3)
        sds = [max(0.0, o["end"] - o["start"]) for o in tail
               if o["placed"] and o.get("start") is not None and o.get("end") is not None]
        mean = sum(sds) / max(1, len(sds))
        sd = (sum((d - mean) ** 2 for d in sds) / max(1, len(sds))) ** 0.5
        res = {"method": "hybrid: whispered head + onset-snapped tail", "confidence": "[inferred]",
               "head_measured_words": k, "head_span_s": [head[0]["start"], head[-1]["end"]],
               "tail_snapped_words": len([t for t in tail if t["placed"]]),
               "tail_spread_s": round(sd, 3), "peaks": len(peaks), "words": len(out),
               "words_out": out}
        json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1)
        print(f"head {k} measured {head[0]['start']:.2f}-{head[-1]['end']:.2f}s  "
              f"tail {res['tail_snapped_words']} snapped  spread {sd:.3f}s  -> {a.out}")
        print("  head:", " ".join(f"{o['w']}@{o['start']:.2f}" for o in head[:5]))
        fmt = lambda o: f"{o['w']}@{o['start']:.2f}" if o.get("start") is not None else f"{o['w']}@?"
        print("  tail:", " ".join(fmt(o) for o in tail[:5]), "...", " ".join(fmt(o) for o in tail[-3:]))
        return 0

    # Per-phrase anchoring. A single peak pool scaled across the whole lyric means one dense stretch
    # shifts every word downstream of it (measured: +/-1.42 s spread, grid dying at 26 s). Instead the
    # lyric is cut into phrases on sentence punctuation, each phrase gets its own time window from the
    # largest silence gaps in the voicing envelope, and the peak pool is spent inside that window only.
    GAP_S = 1.2
    phrases = [ph for ph in re.split(r"(?<=[.!?])\s+", re.sub(r"\[[^\]]*\]", " ", text).strip()) if ph.strip()]

    # phrase windows from the N-1 largest unvoiced runs inside the sung range
    act = [1 if f["voiced"] else 0 for f in _fr] if not a.no_voice_gate else None
    if act is not None:
        runs, i = [], 0
        while i < len(act):
            if act[i]:
                i += 1
                continue
            j = i
            while j < len(act) and not act[j]:
                j += 1
            if i > 0 and j < len(act):
                runs.append((j - i, i, j))
            i = j
        runs.sort(reverse=True)
    else:
        runs = []
    need = max(0, len(phrases) - 1)
    cuts = sorted(r[1] for r in runs[:need]) or []
    if len(cuts) < need:                     # not enough real silence: fall back to even cuts
        step = len(peaks) / max(1, len(phrases))
        cuts = [int(step * k) for k in range(1, len(phrases))]

    out, gaps, ci = [], [], 0
    for pi, ph in enumerate(phrases):
        pw = re.findall(r"[A-Za-z']+", ph)
        if not pw:
            continue
        lo_idx = 0 if pi == 0 else cuts[min(pi - 1, len(cuts) - 1)]
        hi_idx = len(peaks) if pi == len(phrases) - 1 else cuts[min(pi, len(cuts) - 1)]
        lo_idx = min(lo_idx, len(peaks) - 1)
        hi_idx = max(hi_idx, lo_idx + 1)
        pool = peaks[lo_idx:hi_idx]
        syl_sum = sum(syllables(w) for w in pw)
        pps = len(pool) / max(1, syl_sum)
        k = 0
        for w in pw:
            syl = syllables(w)
            if not pool or k >= len(pool):
                out.append({"w": w, "syl": syl, "on": None, "start": None, "end": None,
                            "odf": 0.0, "placed": False, "phrase": pi})
                continue
            t0 = pool[k][0] * frame_s
            if k and t0 - pool[k - 1][0] * frame_s > GAP_S:
                gaps.append([round(pool[k - 1][0] * frame_s, 2), round(t0, 2)])
            out.append({"w": w, "syl": syl, "on": lo_idx + k, "start": round(t0, 3), "end": None,
                        "odf": round(pool[k][1], 3), "placed": True, "phrase": pi})
            k = min(k + max(1, int(round(syl * pps))), len(pool))

    # A word ends where the next word starts. Chaining to a far-future peak is what produced an 11 s
    # "circle" on the first run: the end of a word is a boundary, not the next onset after its span.
    for i, o in enumerate(out[:-1]):
        o["end"] = out[i + 1]["start"]
    if out:
        out[-1]["end"] = round(min(a.duration, (out[-1]["start"] or 0.0) + max(0.25, 0.35 * out[-1]["syl"])), 3)
    for i, o in enumerate(out):
        if o["placed"]:
            continue
        prev = next((p for p in reversed(out[:i]) if p["placed"]), None)
        nxt = next((p for p in out[i + 1:] if p["placed"]), None)
        lo = prev["start"] if prev else 0.0
        hi = nxt["start"] if nxt else a.duration
        o["start"] = round(lo + 0.5 * (hi - lo), 3)
        o["end"] = round(hi, 3)

    # regularity: the whole grid is [inferred] at best; report the spread so it is not mistaken for sync
    placed = [o for o in out if o["placed"]]
    durs = [max(0.0, o["end"] - o["start"]) for o in placed] or [0.0]
    mean = sum(durs) / len(durs)
    sd = math.sqrt(sum((d - mean) ** 2 for d in durs) / len(durs))
    res = {"method": "onset-snap (c11_superflux ODF + c11_voice voiced spans)", "confidence": "[inferred]",
           "frame_s": round(frame_s, 5), "odf_frames": len(odf), "peaks": len(peaks), "words": len(out),
           "voiced_spans": [[round(s, 2), round(e, 2)] for s, e in spans],
           "word_dur_mean_s": round(mean, 3), "word_dur_sd_s": round(sd, 3),
           "phrases": len(phrases), "onset_gaps": gaps, "placed": len(placed), "interpolated": len(out) - len(placed),
           "words_out": out}
    json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1)
    print(f"words {len(out)}  peaks {len(peaks)}  voiced spans {len(spans)}  "
          f"placed {len(placed)}  interpolated {len(out)-len(placed)}  gaps {len(gaps)}")
    print(f"  placed-word dur {mean:.3f}±{sd:.3f}s  -> {a.out}")
    print("  first:", " ".join(f"{o['w']}@{o['start']:.2f}" for o in out[:6]))
    print("  last :", " ".join(f"{o['w']}@{o['start']:.2f}" for o in out[-4:]))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
