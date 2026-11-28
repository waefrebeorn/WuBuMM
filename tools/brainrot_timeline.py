"""brainrot_timeline.py — build and validate the single timeline both picture and sound read.

The format spec (docs/brainrot/BRAINROT_FORMAT_2026.md) says captions, voice and SFX all
hang off one word-timing array. This tool is the source of that array: it takes a script,
derives word timings, checks the format invariants (duration, beat windows, caption width),
and writes JSON that big-mac and the assembler both consume.

Subcommands:
  new      <script.txt> --out tl.json [--wpm 165] [--duration 38] [--title "..."]
  validate <tl.json>
  selftest

Exit codes: 0 ok, 1 validation failed, 2 usage/IO error.
"""
import argparse
import json
import sys

# Format constants, all from the researched spec.
FPS = 30
MAX_WORDS_PER_CAPTION = 2
LONG_WARN_S = 45.0
MIN_S = 22.0
CLIFF_S = 38.0
BEAT_WINDOWS = [(0.0, 3.0, "hook"), (3.0, 15.0, "escalate"),
                (15.0, 25.0, "twist"), (25.0, 38.0, "payoff")]


def _words(text):
    return [w for w in text.replace("\n", " ").split() if w]


def from_script(text, wpm=165.0, duration=None, title=""):
    """Distribute word timings across the spoken span at `wpm`, leaving a CTA tail."""
    words = _words(text)
    if not words:
        raise ValueError("script is empty")
    per_word = 60.0 / wpm
    spoken = len(words) * per_word
    # size the video to the voice: padding a short script out to the cliff is dead air
    dur = duration if duration else round(spoken + 0.8, 2)
    if spoken > dur:
        # compress rather than silently truncate: the script must fit the window
        per_word = dur / len(words)
        spoken = dur
    timings, t = [], 0.0
    for w in words:
        timings.append({"t": round(t, 3), "w": w.upper(), "d": round(per_word, 3)})
        t += per_word
    # a beat grid scaled onto the spoken span so short scripts don't leave dead air
    frac = [0.0, 3.0 / CLIFF_S, 15.0 / CLIFF_S, 25.0 / CLIFF_S]
    beats = [{"t": round(min(dur, spoken * f), 3), "kind": kind}
             for (lo, hi, kind), f in zip(BEAT_WINDOWS, frac)]
    return {
        "schema": "brainrot/1",
        "title": title or words[0],
        "video": {"w": 1080, "h": 1920, "fps": FPS, "dur_s": round(dur, 3)},
        "beats": beats,
        "voice": {"wpm": wpm, "start_s": 0.0},
        "words": timings,
        "sfx": [],
        "bed": {"gain_db": -14},
        "bg": {"speed": 1.25, "muted": True, "y_offset": 0.5},
        "inserts": [],
    }


def validate(tl):
    """Return a list of human-readable problems. Empty list == valid."""
    p = []
    if tl.get("schema") != "brainrot/1":
        p.append(f"schema is {tl.get('schema')!r}, expected 'brainrot/1'")

    v = tl.get("video", {})
    dur = float(v.get("dur_s", 0))
    if (v.get("w"), v.get("h")) != (1080, 1920):
        p.append(f"frame is {v.get('w')}x{v.get('h')}, format requires 1080x1920 (9:16)")
    if v.get("fps") != FPS:
        p.append(f"fps is {v.get('fps')}, format requires {FPS}")
    if dur <= 0:
        p.append("dur_s must be > 0")
    if 0 < dur < MIN_S:
        p.append(f"dur_s {dur} is below the {MIN_S:.0f}s floor of the format — "
                 f"lengthen the script (≈{int(MIN_S*165/60)} words at 165 wpm)")
    if dur > LONG_WARN_S:
        p.append(f"dur_s {dur} exceeds the {LONG_WARN_S:.0f}s ceiling — this stops being the format")

    words = tl.get("words", [])
    if not words:
        p.append("words[] is empty — captions cannot be built")
    prev = -1.0
    for i, w in enumerate(words):
        t = float(w.get("t", -1))
        if t < 0:
            p.append(f"word[{i}] has no timestamp")
        if t < prev - 1e-9:
            p.append(f"word[{i}] ({w.get('w')!r}) at {t} goes backwards from {prev}")
        if dur and t > dur:
            p.append(f"word[{i}] ({w.get('w')!r}) at {t} starts after dur_s {dur}")
        if len(str(w.get("w", "")).split()) > MAX_WORDS_PER_CAPTION:
            p.append(f"word[{i}] {w.get('w')!r} is wider than {MAX_WORDS_PER_CAPTION} words")
        prev = t

    if words and dur:
        last = words[-1]
        span = float(last.get("t", 0)) + float(last.get("d", 0))
        if dur >= MIN_S and span < 0.60 * dur:
            p.append(f"only {span:.1f}s of voice in a {dur:.1f}s video "
                     f"({100*span/dur:.0f}% filled) — dead air kills retention; "
                     f"cut dur_s or lengthen the script")
        if span > dur:
            p.append(f"voice runs {span:.1f}s past dur_s {dur:.1f}s — it will be cut off")

    beats = tl.get("beats", [])
    kinds = [b.get("kind") for b in beats]
    if kinds[:1] != ["hook"]:
        p.append(f"first beat must be 'hook', got {kinds[:1]}")
    if dur and beats and float(beats[0].get("t", 0)) > 0.0:
        p.append("hook must start at t=0 — frame one is the hook")
    last = -1.0
    for b in beats:
        bt = float(b.get("t", -1))
        if bt < last - 1e-9:
            p.append(f"beat {b.get('kind')} at {bt} goes backwards")
        if dur and bt > dur:
            p.append(f"beat {b.get('kind')} at {bt} is past dur_s {dur}")
        last = bt

    for s in tl.get("sfx", []):
        if dur and float(s.get("t", 0)) > dur:
            p.append(f"sfx {s.get('cue')} at {s.get('t')} is past dur_s")
    for ins in tl.get("inserts", []):
        if dur and float(ins.get("t", 0)) > dur:
            p.append(f"insert {ins.get('asset')} at {ins.get('t')} is past dur_s")
        if int(ins.get("frames", 0)) not in (1, 2, 3):
            p.append(f"insert {ins.get('asset')} lasts {ins.get('frames')} frames, spec is 1-3")
    return p


def _selftest():
    text = ("Apple finds out that Banana is pregnant but the baby is half strawberry "
            "and the doctor is a grape who has been lying to the whole fruit bowl for months "
            "so Apple hires a private investigator who turns out to be a raisin with a grudge "
            "against grapes and the raisin digs through the clinic records and finds the "
            "grape has delivered forty seven babies that were never strawberry at all but "
            "blueberry because the grape was paid by the blueberry council to rig it "
            "and Banana hears this live on speakerphone in front of everyone")
    tl = from_script(text, wpm=165, title="selftest")
    probs = validate(tl)
    assert not probs, f"generated timeline is invalid: {probs}"
    assert tl["beats"][0]["t"] == 0.0, "hook must sit at 0"
    assert all(tl["words"][i]["t"] <= tl["words"][i+1]["t"] for i in range(len(tl["words"])-1))
    assert tl["video"]["dur_s"] <= LONG_WARN_S
    # a short script must NOT be padded out to the cliff
    tiny = from_script("apple is pregnant", wpm=165)
    assert tiny["video"]["dur_s"] < 20, f"short script padded to {tiny['video']['dur_s']}s"
    tp = validate(tiny)
    assert any("floor of the format" in x for x in tp), f"short video not flagged: {tp}"
    assert not any("dead air" in x for x in tp), f"short video wrongly called dead air: {tp}"

    # a deliberately broken timeline must be caught on every axis
    bad = json.loads(json.dumps(tl))
    bad["video"]["w"], bad["video"]["h"] = 1920, 1080
    bad["video"]["dur_s"] = 90
    bad["words"][1]["t"] = -5
    bad["beats"][0]["t"] = 1.0
    caught = validate(bad)
    for needle in ("9:16", "exceeds", "backwards", "frame one is the hook"):
        assert any(needle in c for c in caught), f"validator missed {needle!r}: {caught}"

    # compression path: a script longer than the window is squeezed, not truncated
    long_tl = from_script("word " * 400, wpm=165, duration=38)
    assert len(long_tl["words"]) == 400, "compression must not drop words"
    assert long_tl["words"][-1]["t"] < 38, "compressed words must fit inside dur_s"
    assert not validate(long_tl)
    print(f"selftest OK  ({len(tl['words'])} words, {tl['video']['dur_s']}s, "
          f"{len(caught)} faults caught)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd")

    n = sub.add_parser("new")
    n.add_argument("script")
    n.add_argument("--out", required=True)
    n.add_argument("--wpm", type=float, default=165.0)
    n.add_argument("--duration", type=float, default=None)
    n.add_argument("--title", default="")

    v = sub.add_parser("validate")
    v.add_argument("timeline")
    sub.add_parser("selftest")

    a = ap.parse_args()
    if a.cmd == "new":
        with open(a.script, encoding="utf-8") as fh:
            tl = from_script(fh.read(), a.wpm, a.duration, a.title)
        probs = validate(tl)
        with open(a.out, "w", encoding="utf-8") as fh:
            json.dump(tl, fh, indent=1)
        print(f"wrote {a.out}: {len(tl['words'])} words, {tl['video']['dur_s']}s")
        for pr in probs:
            print("  PROBLEM:", pr)
        return 1 if probs else 0
    if a.cmd == "validate":
        with open(a.timeline, encoding="utf-8") as fh:
            probs = validate(json.load(fh))
        if not probs:
            print("VALID")
            return 0
        for pr in probs:
            print("PROBLEM:", pr)
        return 1
    if a.cmd == "selftest":
        _selftest()
        return 0
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
