#!/usr/bin/env python3
"""Mux a WuBuMM video take with the decoded H3 audio into one mp4.

    python3 tools/mux_take.py video.mp4 audio.f32 out.mp4 [--sr 44100]

The audio decoder (`c_h3_audio_st.exe`) writes planar float32, `[2, N]` (ch0 then ch1), normalised
to [-1, 1]. Some runs write interleaved; this reads the file size and takes whichever split makes
the two halves the same length, so it cannot silently produce a chipmunk track.

Video is copied, never re-encoded: the take's frames are already the deliverable and a second
generation of h264 is a quality loss for nothing.
"""
import os
import subprocess
import sys
import wave

import numpy as np


def load_audio(path, sr, planar=None):
    a = np.fromfile(path, dtype=np.float32)
    if a.size % 2:
        a = a[:-1]
    if planar is None:
        # [2, N] planar => first half is ch0. Interleaved LRLR => odd/even.
        half = a.size // 2
        flat_l, flat_r = a[:half], a[half:]
        inter_l, inter_r = a[0::2], a[1::2]
        # Planar channels are contiguous time series, so their adjacent-sample correlation is high;
        # interleaved read of planar data (or vice versa) destroys it. Pick the higher one.
        def ac(x):
            if x.size < 3:
                return 0.0
            x = x - x.mean()
            return float(np.abs((x[1:] * x[:-1]).mean()) / (x.std() ** 2 + 1e-12))
        planar_score = ac(flat_l) + ac(flat_r)
        inter_score = ac(inter_l) + ac(inter_r)
        planar = planar_score >= inter_score
        print(f"  layout: {'planar' if planar else 'interleaved'} "
              f"(ac {planar_score:.3f} vs {inter_score:.3f})")
    if planar:
        half = a.size // 2
        l, r = a[:half], a[half:]
        n = min(l.size, r.size)
        l, r = l[:n], r[:n]
    else:
        l, r = a[0::2], a[1::2]
    return np.stack([l, r], axis=1)


def write_wav(path, stereo, sr):
    pcm = (np.clip(stereo, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def main(argv):
    if len(argv) < 4:
        print(__doc__)
        return 2
    video, audio, out = argv[1], argv[2], argv[3]
    sr = 44100
    if "--sr" in argv:
        sr = int(argv[argv.index("--sr") + 1])
    stereo = load_audio(audio, sr)
    dur = len(stereo) / sr
    print(f"  audio: {len(stereo)} samples/ch @ {sr} Hz = {dur:.2f} s  "
          f"rms {np.sqrt((stereo ** 2).mean()):.4f}  peak {np.abs(stereo).max():.3f}")
    wav = os.path.splitext(out)[0] + ".wav"
    write_wav(wav, stereo, sr)
    r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", video, "-i", wav,
                        "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy",
                        "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
                        "-shortest", out], capture_output=True)
    if r.returncode:
        print("ffmpeg failed:", r.stderr.decode()[:800])
        return 1
    print(f"  wrote {out}  {os.path.getsize(out)/1e6:.2f} MB  (video copied, aac 192k)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
