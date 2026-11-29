#!/usr/bin/env python3
"""timed_plan.py — validate a SlopCannon-shaped timed plan and cut its scene audio.

Two jobs, one contract. The plan format is the community's (`references/timed-plan.md` in
AirBuddDwyer/slopcannon-quickstart) because every rule in it exists to make sync
deterministic; adopting it means a plan written for the Cannon also runs here.

  validate: schema, contiguity, 5-15 s scenes, cast limits, <d> spans, silent-mouth rule,
            immutable speaker IDs, duration vs the decoded audio.
  slice:    cut the LEAD stem into 24 kHz mono WAVs, exactly [startMs, endMs) per scene,
            silence-padded to the request length — the shape an audio-conditioned model
            (H3 Ref2VA) is given, and the shape the assembler trims back to.

Usage:
  python tools/timed_plan.py validate plan.json --audio lead.wav
  python tools/timed_plan.py slice plan.json --track lead.wav --out build/slices [--seconds 10]
  python tools/timed_plan.py selftest

Exit code 0 = pass. Any violation prints `FAIL <scene> <rule>: <detail>` and exits 1.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

SCHEMA_VERSION = 1
MIN_MS, MAX_MS = 5000, 15000
MAX_SCENES, MAX_CAST, MAX_NAME, MAX_BEAT = 512, 9, 40, 2800
DURATION_TOLERANCE_MS = 250
SR = 24000

SING_VERBS = re.compile(r"\b(sings?|singing|raps?|rapping|whispers?|lip[- ]?sync(s|ed|ing)?|"
                        r"mouths? (the|a) (line|words?))\b", re.I)
D_SPAN = re.compile(r"<d>\s*\[([A-Za-z-]+)\]\s*(.+?)\s*</d>", re.S)
SPEAKER = re.compile(r"\(S(\d+)\)")
SILENT_PHRASES = re.compile(r"(mouth (remains|stays|is) closed|mouths (stay|remain) closed|"
                            r"closed[- ]mouth|remains? (vocally )?silent|stays? vocally silent|"
                            r"does not sing|do not sing)", re.I)


def _err(errors: list[str], where: str, rule: str, detail: str) -> None:
    errors.append(f"FAIL {where} {rule}: {detail}")


def validate(plan: dict, audio_ms: float | None = None) -> list[str]:
    e: list[str] = []
    if not isinstance(plan, dict):
        return ["FAIL plan schema: not a JSON object"]
    if plan.get("schemaVersion") != SCHEMA_VERSION:
        _err(e, "plan", "schema", f"schemaVersion must be {SCHEMA_VERSION}")
    dur = plan.get("durationMs")
    if not isinstance(dur, int) or dur <= 0:
        _err(e, "plan", "duration", "durationMs must be a positive integer")
        dur = 0
    scenes = plan.get("scenes")
    if not isinstance(scenes, list) or not scenes:
        _err(e, "plan", "scenes", "scenes must be a non-empty list")
        return e
    if len(scenes) > MAX_SCENES:
        _err(e, "plan", "scenes", f"{len(scenes)} > {MAX_SCENES}")

    prev_end = None
    speaker_ids: dict[str, str] = {}
    for i, s in enumerate(scenes):
        w = f"scene[{i}]"
        if not isinstance(s, dict):
            _err(e, w, "shape", "not an object")
            continue
        a, b = s.get("startMs"), s.get("endMs")
        if not (isinstance(a, int) and isinstance(b, int)):
            _err(e, w, "times", "startMs/endMs must be integers")
            continue
        if i == 0 and a != 0:
            _err(e, w, "contiguity", "first scene must start at 0")
        if prev_end is not None and a != prev_end:
            _err(e, w, "contiguity", f"startMs {a} != previous endMs {prev_end}")
        prev_end = b
        ln = b - a
        if not (MIN_MS <= ln <= MAX_MS):
            _err(e, w, "duration", f"{ln} ms outside {MIN_MS}-{MAX_MS}")
        cast = s.get("cast") or []
        if not isinstance(cast, list):
            _err(e, w, "cast", "cast must be a list")
            cast = []
        if len(cast) > MAX_CAST:
            _err(e, w, "cast", f"{len(cast)} > {MAX_CAST}")
        norm = [str(c).strip().lower() for c in cast]
        for c in cast:
            if len(str(c)) > MAX_NAME:
                _err(e, w, "cast", f"name longer than {MAX_NAME} chars: {c!r}")
        if len(set(norm)) != len(norm):
            _err(e, w, "cast", "duplicate cast name")
        beat = s.get("beat") or ""
        if not isinstance(beat, str) or not beat.strip():
            _err(e, w, "beat", "beat must be non-empty")
            beat = ""
        if len(beat) > MAX_BEAT:
            _err(e, w, "beat", f"{len(beat)} chars > {MAX_BEAT}")
        spans = list(D_SPAN.finditer(beat))
        if SING_VERBS.search(beat) and not spans:
            _err(e, w, "vocals", "a sing/rap/whisper verb with no <d>[Language]...</d> span")
        ids_in_beat = set(SPEAKER.findall(beat))
        if spans and cast:
            # every <d> span must be attributable to a cast name via (Sn)
            if not ids_in_beat:
                _err(e, w, "vocals", "<d> span with no (Sn) speaker id")
            if len(cast) > 1 and not SILENT_PHRASES.search(beat):
                _err(e, w, "silent-mouth", "multi-cast singing scene needs an explicit closed-mouth sentence")
        for m in re.finditer(r"([A-Za-z_][\w .'-]{0,39}?)\s*\(S(\d+)\)", beat):
            name, sid = m.group(1).strip().lower(), f"S{m.group(2)}"
            if speaker_ids.setdefault(name, sid) != sid:
                _err(e, w, "speaker-id", f"{name} mapped to {sid}, earlier {speaker_ids[name]}")
    if prev_end is not None and dur and prev_end != dur:
        _err(e, "plan", "duration", f"final endMs {prev_end} != durationMs {dur}")
    if audio_ms is not None and dur and abs(audio_ms - dur) > DURATION_TOLERANCE_MS:
        _err(e, "plan", "audio", f"durationMs {dur} vs decoded {audio_ms:.0f} ms "
                                 f"(tolerance {DURATION_TOLERANCE_MS})")
    return e


def _tool(name: str) -> str:
    p = shutil.which(name)
    if p:
        return p
    for cand in (rf"C:/msys64/mingw64/bin/{name}.exe", rf"C:/msys64/usr/bin/{name}.exe"):
        if os.path.exists(cand):
            return cand
    raise SystemExit(f"{name} not found")


def audio_duration_ms(path: str) -> float:
    out = subprocess.run([_tool("ffprobe"), "-v", "error", "-show_entries", "format=duration",
                          "-of", "default=nw=1:nk=1", path], capture_output=True, text=True, check=True)
    return float(out.stdout.strip()) * 1000.0


def slice_scenes(plan: dict, track: str, outdir: str, request_s: int | None, lead_silence=True) -> dict:
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"track": os.path.abspath(track), "sr": SR, "scenes": []}
    for i, s in enumerate(plan["scenes"]):
        a, b = int(s["startMs"]), int(s["endMs"])
        dur = b - a
        req = request_s if request_s else max(5, min(15, round(dur / 1000) ))
        want_samples = int(round(req * SR))
        raw = Path(tempfile.mkdtemp()) / f"s{i}.wav"
        subprocess.run([_tool("ffmpeg"), "-y", "-v", "error", "-ss", f"{a/1000:.3f}",
                        "-t", f"{dur/1000:.3f}", "-i", track, "-ac", "1", "-ar", str(SR),
                        "-f", "wav", str(raw)], check=True)
        import soundfile as sf
        import numpy as np
        x, sr = sf.read(str(raw), dtype="float32")
        if x.ndim > 1:
            x = x.mean(axis=1)
        exp = int(round(dur / 1000 * SR))
        if len(x) > exp:
            x = x[:exp]
        elif len(x) < exp:
            x = np.pad(x, (0, exp - len(x)))
        y = np.zeros(want_samples, dtype="float32")
        y[:exp] = x                                         # slice at local zero, silence after
        path = out / f"scene_{i:03d}.wav"
        sf.write(str(path), y, SR, subtype="PCM_16")
        got, _ = sf.read(str(path), dtype="float32")
        h = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        manifest["scenes"].append({
            "scene": i, "startMs": a, "endMs": b, "slice_samples": exp,
            "request_s": req, "file_samples": int(len(got)), "sr": SR,
            "sha256": h, "path": str(path),
            "size_exact": bool(len(got) == want_samples and abs(len(got) / SR - req) < 1e-6),
        })
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def selftest() -> int:
    import numpy as np
    import soundfile as sf
    d = Path(tempfile.mkdtemp())
    track = d / "lead.wav"
    t = np.arange(int(20 * SR)) / SR
    sf.write(str(track), (0.1 * np.sin(2 * np.pi * 220 * t)).astype("float32"), SR)
    plan = {
        "schemaVersion": 1, "durationMs": 20000,
        "scenes": [
            {"startMs": 0, "endMs": 10000, "cast": ["LEAD", "FRIEND"],
             "beat": "[Shot 1] LEAD (toward camera; static) at a table. At 00:00.000, LEAD (S1) sings, "
                     "<d>[English]We carry the morning home.</d> FRIEND listens and FRIEND's mouth remains "
                     "closed for the full line."},
            {"startMs": 10000, "endMs": 20000, "cast": ["FRIEND"],
             "beat": "[Shot 1] FRIEND (three-quarter left; still) in a doorway. At 00:12.400, FRIEND (S2) "
                     "sings, <d>[English]I hear it beyond the door.</d>"},
        ],
    }
    bad = json.loads(json.dumps(plan))
    bad["scenes"][1]["startMs"] = 9000                     # contiguity break
    bad["scenes"][0]["beat"] = "[Shot 1] LEAD sings the line."   # verb with no <d>
    bad["scenes"][0]["endMs"] = 3000                        # too short

    e_good = validate(plan, audio_duration_ms(str(track)))
    e_bad = validate(bad, audio_duration_ms(str(track)))
    man = slice_scenes(plan, str(track), str(d / "slices"), None)
    ok_slices = all(s["size_exact"] and s["slice_samples"] == 10000 * SR // 1000 for s in man["scenes"])
    print(f"selftest: good plan errors={len(e_good)} (expect 0)")
    print(f"selftest: bad plan errors={len(e_bad)} (expect 3):")
    for x in e_bad:
        print("   ", x)
    print(f"selftest: slices={len(man['scenes'])} exact={ok_slices} "
          f"req_s={[s['request_s'] for s in man['scenes']]}")
    return 0 if (not e_good and len(e_bad) == 3 and ok_slices) else 1


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("validate")
    v.add_argument("plan")
    v.add_argument("--audio")
    s = sub.add_parser("slice")
    s.add_argument("plan")
    s.add_argument("--track", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--seconds", type=int, default=None, help="request length per scene (default: scene length)")
    sub.add_parser("selftest")
    a = ap.parse_args(argv)

    if a.cmd == "selftest":
        return selftest()

    plan = json.loads(Path(a.plan).read_text(encoding="utf-8"))
    if a.cmd == "validate":
        errs = validate(plan, audio_duration_ms(a.audio) if a.audio else None)
        print("\n".join(errs) if errs else f"PASS {len(plan['scenes'])} scenes, "
              f"{plan['durationMs']} ms")
        return 0 if not errs else 1

    errs = validate(plan, audio_duration_ms(a.track))
    if errs:
        print("\n".join(errs))
        return 1
    man = slice_scenes(plan, a.track, a.out, a.seconds)
    bad = [x for x in man["scenes"] if not x["size_exact"]]
    print(f"sliced {len(man['scenes'])} scenes -> {a.out}/MANIFEST.json; "
          f"exact={len(man['scenes']) - len(bad)}/{len(man['scenes'])}")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
