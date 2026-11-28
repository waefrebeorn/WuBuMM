"""brainrot_align.py — real word timings from the rendered voice track.

`brainrot_timeline.py new` distributes words evenly at a chosen wpm. That is a guess: real
narration has pauses, emphasis and variable pacing, so captions drift within a second or two.
This tool runs Whisper over the actual audio and emits the same timeline schema with **measured**
word times.

When Whisper's word count matches the script, the script's own spelling wins and Whisper only
supplies the clock (best of both: exact text, real timing). When they disagree, the tool says so
and uses Whisper's words, because a caption that matches the audio beats a caption that matches
the script.

Usage:
  python tools/brainrot_align.py <script.txt> <audio.wav|mp3> --out tl.json [--model base]
  python tools/brainrot_align.py <script.txt> <audio> --out tl.json --check   # align, then validate
"""
import argparse
import json
import os
import re
import sys

SCHEMA = "brainrot/1"
MIN_S, MAX_S = 22.0, 45.0


def _norm(w):
    """Normalise a word for comparison: strip punctuation, lowercase, keep digits."""
    return re.sub(r"[^a-z0-9']", "", w.lower())


def _audio_duration(path):
    import soundfile as sf
    try:
        info = sf.info(path)
        return float(info.frames) / float(info.samplerate)
    except Exception:
        pass
    import librosa
    return float(librosa.get_duration(path=path))


def transcribe_words(audio_path, model_name="base", language="en"):
    import whisper
    model = whisper.load_model(model_name)
    res = model.transcribe(audio_path, word_timestamps=True, language=language, fp16=False)
    out = []
    for seg in res.get("segments", []):
        for w in seg.get("words", []):
            word = str(w.get("word", "")).strip()
            if not word:
                continue
            out.append({"t": round(float(w["start"]), 3),
                        "w": word,
                        "d": round(max(0.03, float(w["end"]) - float(w["start"])), 3)})
    return out, (res.get("text") or "").strip()


def build(script_text, audio_path, model_name="base", language="en"):
    script_words = [w for w in script_text.replace("\n", " ").split() if w]
    heard, transcript = transcribe_words(audio_path, model_name, language)
    dur = _audio_duration(audio_path)

    script_norm = [_norm(w) for w in script_words]
    heard_norm = [_norm(w.get("w", "")) for w in heard]

    # Align the two sequences instead of demanding equal counts. Whisper drops or merges
    # words (contractions, hyphenation), and an all-or-nothing count check throws away a
    # perfectly usable clock when it does. SequenceMatcher keeps the script's spelling and
    # takes only timings from the audio; unmatched script words are interpolated locally.
    import difflib

    sm = difflib.SequenceMatcher(a=script_norm, b=heard_norm, autojunk=False)
    words = [None] * len(script_words)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                h = heard[j1 + k]
                words[i1 + k] = {"t": h["t"], "w": script_words[i1 + k].upper(), "d": h["d"]}
        elif tag in ("replace", "delete"):
            # script words with no direct counterpart: spread them across the heard span
            span_words = list(range(i1, i2))
            if j2 > j1:
                t0, t1 = heard[j1]["t"], heard[j2 - 1]["t"] + heard[j2 - 1]["d"]
            elif i1 > 0 and words[i1 - 1]:
                t0, t1 = words[i1 - 1]["t"] + words[i1 - 1]["d"], words[i1 - 1]["t"] + words[i1 - 1]["d"] + 0.12 * len(span_words)
            else:
                t0, t1 = 0.0, 0.12 * max(1, len(span_words))
            step = (t1 - t0) / max(1, len(span_words))
            for n, idx in enumerate(span_words):
                words[idx] = {"t": round(t0 + n * step, 3), "w": script_words[idx].upper(),
                              "d": round(max(0.03, step), 3)}
        # 'insert' = whisper heard something not in the script: nothing to place

    eq_chars = sum(i2 - i1 for tag, i1, i2, j1, j2 in sm.get_opcodes() if tag == "equal")
    coverage = eq_chars / max(1, len(script_norm))
    words = [w for w in words if w]        # any trailing None (script words past the audio)
    # monotonic repair: interpolation can land a word on its neighbour
    for i in range(1, len(words)):
        if words[i]["t"] < words[i - 1]["t"]:
            words[i]["t"] = round(words[i - 1]["t"] + 0.01, 3)

    if coverage < 0.5:
        # too little agreement to trust the mapping: fall back to what was actually said
        words = [{"t": h["t"], "w": h["w"].upper().strip(), "d": h["d"]} for h in heard]
        text_source = f"whisper transcript (script match only {coverage:.0%})"
    else:
        text_source = f"script spelling + whisper clock ({coverage:.0%} word match)"

    # beats: scale the spec windows onto the measured spoken span
    spoken_end = (words[-1]["t"] + words[-1]["d"]) if words else dur
    frac = [0.0, 3.0 / 38.0, 15.0 / 38.0, 25.0 / 38.0]
    kinds = ["hook", "escalate", "twist", "payoff"]
    beats = [{"t": round(min(dur, spoken_end * f), 3), "kind": k} for f, k in zip(frac, kinds)]

    return {
        "schema": SCHEMA,
        "title": (script_words[0] if script_words else "untitled"),
        "video": {"w": 1080, "h": 1920, "fps": 30, "dur_s": round(dur, 3)},
        "beats": beats,
        "voice": {"source": os.path.basename(audio_path), "aligner": f"whisper-{model_name}",
                  "text_source": text_source},
        "words": words,
        "sfx": [],
        "bed": {"gain_db": -14},
        "bg": {"speed": 1.25, "muted": True, "y_offset": 0.5},
        "inserts": [],
    }


def report(tl):
    """Human-facing sanity lines: coverage, drift risk, duration window."""
    dur = tl["video"]["dur_s"]
    words = tl["words"]
    spoken = (words[-1]["t"] + words[-1]["d"]) if words else 0.0
    lines = [f"audio {dur:.2f}s   words {len(words)}   voice fills {100*spoken/dur if dur else 0:.0f}%"]
    if dur < MIN_S:
        lines.append(f"WARN: {dur:.1f}s is below the {MIN_S:.0f}s format floor")
    if dur > MAX_S:
        lines.append(f"WARN: {dur:.1f}s exceeds the {MAX_S:.0f}s ceiling")
    gaps = [(words[i]["t"] + words[i]["d"], words[i+1]["t"]) for i in range(len(words)-1)]
    longest = max((b - a for a, b in gaps), default=0.0)
    if longest > 0.6:
        lines.append(f"NOTE: longest pause {longest:.2f}s (captions will hold)")
    lines.append(f"text source: {tl['voice']['text_source']}")
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("script")
    ap.add_argument("audio")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="base", help="whisper size: tiny/base/small/medium/large")
    ap.add_argument("--language", default="en")
    a = ap.parse_args()

    for p in (a.script, a.audio):
        if not os.path.exists(p):
            print(f"error: missing {p}", file=sys.stderr)
            return 2

    with open(a.script, encoding="utf-8") as fh:
        tl = build(fh.read(), a.audio, a.model, a.language)
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(tl, fh, indent=1)

    print(f"wrote {a.out}: {len(tl['words'])} words over {tl['video']['dur_s']}s")
    for ln in report(tl):
        print("  " + ln)
    return 0


if __name__ == "__main__":
    sys.exit(main())
