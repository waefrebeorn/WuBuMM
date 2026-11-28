"""brainrot_mix.py — lay a background audio bed under a main track, the way Reels does it.

Reels' "background audio" is not a plain volume knob: the bed sits low, gets filtered so it
reads as *background* (a phone/laptop speaker, not the mix), and **ducks** out of the way
whenever the main voice is speaking, then comes back in the gaps. That is what makes a bed
feel like it belongs under the picture instead of fighting it.

Chain (ffmpeg):
  bed -> lowpass -> volume -> sidechaincompress(keyed by main) -> amix with main

`--duck-db` is how deep the bed drops while the voice is present (negative). `--threshold`
sets how loud the voice must be to trigger ducking.

Usage:
  python tools/brainrot_mix.py --main voice.wav --bed ambience.wav --out mixed.wav \
      [--bed-db -16] [--duck-db -12] [--lowpass 3200] [--main-db 0] [--no-duck]

Writes 48 kHz stereo AAC-ready WAV. Prints the measured loudness of both inputs and the mix
so the result is a number, not a guess.
"""
import argparse
import json
import os
import subprocess
import sys


def _probe(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                        "-show_entries", "stream=sample_rate,channels",
                        "-of", "json", path], capture_output=True, text=True)
    try:
        d = json.loads(r.stdout)
        dur = float(d["format"]["duration"])
        st = d["streams"][0]
        return dur, int(st["sample_rate"]), int(st["channels"])
    except Exception:
        return None, None, None


def _loudness(path):
    """EBU R128 integrated loudness in LUFS, via ffmpeg's loudnorm analysis pass."""
    r = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", path,
                        "-af", "loudnorm=print_format=json", "-f", "null", "-"],
                       capture_output=True, text=True)
    try:
        tail = r.stderr[r.stderr.rindex("{"):r.stderr.rindex("}") + 1]
        return float(json.loads(tail)["input_i"])
    except Exception:
        return None


def mix(main, bed, out, bed_db=-16.0, duck_db=-12.0, lowpass=3200,
        main_db=0.0, duck=True, threshold=0.02, ratio=20.0, bed_delay_ms=0):
    if not os.path.exists(main):
        raise SystemExit(f"missing main: {main}")
    if not os.path.exists(bed):
        raise SystemExit(f"missing bed: {bed}")

    # bed: band-limit so it sits behind the voice, then set its level
    bed_chain = f"lowpass=f={lowpass},volume={bed_db}dB"
    if bed_delay_ms:
        bed_chain += f",adelay={int(bed_delay_ms)}|{int(bed_delay_ms)}"
    if duck:
        # ducking is applied to the bed only, keyed by the untouched main track
        graph = (
            f"[1:a]{bed_chain}[bed];"
            f"[bed][0:a]sidechaincompress=threshold={threshold}:ratio={ratio}:"
            f"attack=10:release=300:makeup=1[ducked];"
            f"[0:a]volume={main_db}dB[main];"
            f"[ducked]volume={duck_db}dB[bedq];"
            f"[main][bedq]amix=inputs=2:duration=first:dropout_transition=0:normalize=0[mix]"
        )
    else:
        graph = (
            f"[1:a]{bed_chain}[bed];"
            f"[0:a]volume={main_db}dB[main];"
            f"[main][bed]amix=inputs=2:duration=first:dropout_transition=0:normalize=0[mix]"
        )

    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
           "-i", main, "-i", bed,
           "-filter_complex", graph, "-map", "[mix]",
           "-ar", "48000", "-ac", "2", out]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stderr[-1500:], file=sys.stderr)
        raise SystemExit(f"ffmpeg failed ({r.returncode})")
    return out


def main_cli():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--main", required=True, help="the voice/dialogue track")
    ap.add_argument("--bed", required=True, help="background audio laid underneath")
    ap.add_argument("--out", required=True)
    ap.add_argument("--bed-db", type=float, default=-16.0)
    ap.add_argument("--duck-db", type=float, default=-12.0,
                    help="extra attenuation while the voice is speaking")
    ap.add_argument("--lowpass", type=int, default=3200)
    ap.add_argument("--main-db", type=float, default=0.0)
    ap.add_argument("--threshold", type=float, default=0.02)
    ap.add_argument("--ratio", type=float, default=20.0)
    ap.add_argument("--bed-delay", type=int, default=0, dest="bed_delay_ms",
                    help="ms of lag on the bed (use when bed and main are the same clip)")
    ap.add_argument("--no-duck", action="store_true")
    a = ap.parse_args()

    for label, p in (("main", a.main), ("bed", a.bed)):
        d, sr, ch = _probe(p)
        print(f"{label:5s} {os.path.basename(p):28s} {d:7.2f}s  {sr} Hz  {ch} ch  {_loudness(p)} LUFS")

    mix(a.main, a.bed, a.out, a.bed_db, a.duck_db, a.lowpass, a.main_db,
        not a.no_duck, a.threshold, a.ratio, a.bed_delay_ms)

    d, sr, ch = _probe(a.out)
    print(f"mix   {os.path.basename(a.out):28s} {d:7.2f}s  {sr} Hz  {ch} ch  {_loudness(a.out)} LUFS")
    return 0


if __name__ == "__main__":
    sys.exit(main_cli())
