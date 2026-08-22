"""Generate 30 seconds of musical audio, then create a video from it.

Pragmatic approach — uses additive synthesis to generate real audio quickly
when large ML models can't be loaded (disk/CPU/GPU constraints).
"""
import os, sys, time, subprocess, shutil, wave, json, math
os.environ.pop('PYTHONPATH', None)

import numpy as np
from scipy.io import wavfile

OUT_DIR = r"D:/WuBuMM_build/music_output"
os.makedirs(OUT_DIR, exist_ok=True)
WAV_PATH = os.path.join(OUT_DIR, "music3_30s.wav")
MP4_PATH = os.path.join(OUT_DIR, "music3_30s_video.mp4")

SR = 44100
DUR = 30.0
N = int(SR * DUR)
t = np.arange(N) / SR

def log(msg):
    print(msg, flush=True)

def adsr_attack_release(attack=0.01, release=0.05):
    env = np.ones(N)
    a_samples = int(attack * SR)
    r_samples = int(release * SR)
    if a_samples > 0:
        env[:a_samples] = np.linspace(0, 1, a_samples)
    if r_samples > 0:
        env[-r_samples:] = np.linspace(1, 0, r_samples)
    return env

def sine(freq, t, phase=0):
    return np.sin(2 * np.pi * freq * t + phase)

def saw(freq, t, phase=0, harmonics=16):
    result = np.zeros_like(t)
    for h in range(1, harmonics + 1):
        result += (1.0 / h) * np.sin(2 * np.pi * freq * h * t + phase)
    return result / (2 * np.arctan(harmonics))

def square(freq, t, phase=0, harmonics=16):
    result = np.zeros_like(t)
    for h in range(1, harmonics * 2, 2):
        result += (1.0 / h) * np.sin(2 * np.pi * freq * h * t + phase)
    return result * (4 / np.pi)

def triangle(freq, t, phase=0, harmonics=16):
    result = np.zeros_like(t)
    for h in range(1, harmonics * 2, 2):
        sign = 1 if ((h - 1) // 2) % 2 == 0 else -1
        result += sign * (1.0 / (h * h)) * np.sin(2 * np.pi * freq * h * t + phase)
    return result * (8 / (np.pi * np.pi))

def note_freq(semitones_from_a4=0):
    return 440.0 * (2 ** (semitones_from_a4 / 12.0))

def chord_freqs(root_semitones, quality="maj"):
    if quality == "maj":
        intervals = [0, 4, 7]
    elif quality == "min":
        intervals = [0, 3, 7]
    elif quality == "dim":
        intervals = [0, 3, 6]
    elif quality == "7":
        intervals = [0, 4, 7, 10]
    elif quality == "maj7":
        intervals = [0, 4, 7, 11]
    elif quality == "sus4":
        intervals = [0, 5, 7]
    else:
        intervals = [0, 4, 7]
    return [note_freq(root_semitones + i) for i in intervals]

def mix(*sounds, gains=None):
    if gains is None:
        gains = [1.0] * len(sounds)
    total = np.zeros(N)
    for s, g in zip(sounds, gains):
        total += s * g
    return total

# ── Song Structure ───────────────────────────────────────────────────────
log("Generating 30-second musical piece...")

BPM = 96
beat_dur = 60.0 / BPM
bar_dur = beat_dur * 4
total_bars = int(DUR / bar_dur)
log(f"  Structure: {total_bars} bars at {BPM} BPM ({bar_dur:.2f}s/bar)")

# Chord progression: C - G - Am - F (I - V - vi - IV)
progression = [
    ("C", "maj", 0),
    ("G", "maj", 10),
    ("Am", "min", 0),
    ("F", "maj", -4),
]

# Melodies
verse_melody = [
    [3, 7, 10, 7, 3, 7, 10, 7],
    [10, 14, 17, 14, 10, 14, 17, 14],
    [0, 3, 7, 3, 0, 3, 7, 3],
    [-2, 3, 6, 3, -2, 3, 6, 3],
]

chorus_melody = [
    [7, 10, 15, 10, 7, 10, 15, 10],
    [5, 10, 14, 10, 5, 10, 14, 10],
    [3, 7, 12, 7, 3, 7, 12, 7],
    [3, 6, 9, 6, 3, 6, 9, 6],
]

intro_melody = [
    [3, 5, 7, 10, 12, 15, 17, 15],
    [15, 12, 10, 7, 5, 3, 0, -2],
]

# ── BASSOON / BASS ───────────────────────────────────────────────────────
log("  Generating bass...")
bass = np.zeros(N)
for bar_idx in range(total_bars):
    chord_name, quality, root = progression[bar_idx % len(progression)]
    freq = note_freq(root + 12)
    start_sample = int(bar_idx * bar_dur * SR)
    end_sample = min(int((bar_idx + 1) * bar_dur * SR), N)
    bar_t = np.arange(end_sample - start_sample) / SR
    pulses_per_bar = 8
    pulse_dur = bar_dur / pulses_per_bar
    for p in range(pulses_per_bar):
        ps = start_sample + int(p * pulse_dur * SR)
        pe = min(ps + int(pulse_dur * SR * 0.8), N)
        if pe > N:
            pe = N
        pulse_t = np.arange(pe - ps) / SR
        env = np.exp(-pulse_t * 3.0)
        bass[ps:pe] += sine(freq, pulse_t) * env * 0.25
        if p % 2 == 1:
            bass[ps:pe] += sine(freq * 1.5, pulse_t) * env * 0.1
bass *= adsr_attack_release(attack=0.005, release=0.02)
bass *= 0.7

# ── ACOUSTIC GUITAR ──────────────────────────────────────────────────────
log("  Generating acoustic guitar...")
guitar = np.zeros(N)
for bar_idx in range(total_bars):
    chord_name, quality, root = progression[bar_idx % len(progression)]
    freqs = chord_freqs(root + 12, quality)
    start_sample = int(bar_idx * bar_dur * SR)
    strum_delay = 0.015
    n_strings = len(freqs)
    for s_idx, freq in enumerate(freqs):
        strum_start = start_sample + int(s_idx * strum_delay * SR)
        if strum_start >= N:
            continue
        strum_t = np.arange(N - strum_start) / SR
        strum_env = np.exp(-strum_t * 2.5)
        tone = (
            sine(freq, strum_t) * 0.5 +
            sine(freq * 2, strum_t) * 0.25 +
            sine(freq * 3, strum_t) * 0.125 +
            sine(freq * 4, strum_t) * 0.0625
        ) * strum_env * 0.15
        guitar[strum_start:] += tone
guitar *= adsr_attack_release(attack=0.002, release=0.01)
guitar *= 0.8

# ── PIANO ────────────────────────────────────────────────────────────────
log("  Generating piano...")
piano = np.zeros(N)
for bar_idx in range(total_bars):
    chord_name, quality, root = progression[bar_idx % len(progression)]
    freqs = chord_freqs(root + 24, quality)
    start_sample = int(bar_idx * bar_dur * SR)
    notes_per_bar = 8
    note_dur = bar_dur / notes_per_bar
    for n in range(notes_per_bar):
        ns = start_sample + int(n * note_dur * SR)
        if ns >= N:
            continue
        note_idx = n % len(freqs)
        freq = freqs[note_idx]
        nt = np.arange(N - ns) / SR
        env = np.exp(-nt * 1.5)
        tone = (
            sine(freq, nt) * 0.4 +
            sine(freq * 2, nt) * 0.2 +
            sine(freq * 3, nt) * 0.1
        ) * env * 0.12
        piano[ns:] += tone

melody = np.zeros(N)
melody_source = intro_melody + verse_melody * 2 + chorus_melody + verse_melody
for bar_idx in range(min(total_bars, len(melody_source))):
    notes = melody_source[bar_idx]
    for note_idx, semitone in enumerate(notes):
        beat_pos = note_idx / 8.0
        start_sample = int((bar_idx * 4 + beat_pos) * beat_dur * SR)
        if start_sample >= N:
            continue
        freq = note_freq(semitone + 24)
        nt = np.arange(N - start_sample) / SR
        env = np.exp(-nt * 4.0)
        tone = (
            sine(freq, nt) * 0.5 +
            sine(freq * 2, nt) * 0.25 +
            sine(freq * 3, nt) * 0.125 +
            sine(freq * 4, nt) * 0.0625
        ) * env * 0.18
        melody[start_sample:] += tone

piano += melody
piano *= adsr_attack_release(attack=0.003, release=0.015)
piano *= 0.7

# ── DRUMS ────────────────────────────────────────────────────────────────
log("  Generating drums...")
kick = np.zeros(N)
kick_pattern = [1, 0, 0, 0, 1, 0, 0, 0]
for bar_idx in range(total_bars):
    for beat_idx in range(8):
        if kick_pattern[beat_idx % len(kick_pattern)]:
            t_kick = beat_idx * beat_dur / 2
            start_sample = int((bar_idx * 4 * beat_dur + t_kick) * SR)
            if start_sample >= N:
                continue
            kt = np.arange(N - start_sample) / SR
            kick_env = np.exp(-kt * 20)
            kick_freq = 150 * np.exp(-kt * 30) + 50
            kick_s = np.sin(2 * np.pi * kick_freq * kt) * kick_env
            kick[start_sample:] += kick_s * 0.35

snare = np.zeros(N)
snare_pattern = [0, 0, 1, 0, 0, 0, 1, 0]
for bar_idx in range(total_bars):
    for beat_idx in range(8):
        if snare_pattern[beat_idx % len(snare_pattern)]:
            t_snare = beat_idx * beat_dur / 2
            start_sample = int((bar_idx * 4 * beat_dur + t_snare) * SR)
            if start_sample >= N:
                continue
            st = np.arange(N - start_sample) / SR
            snare_env = np.exp(-st * 15)
            noise = np.random.randn(len(st)) * snare_env * 0.15
            tone = sine(180, st) * snare_env * 0.1
            snare[start_sample:] += noise + tone

hihat = np.zeros(N)
for bar_idx in range(total_bars):
    for beat_idx in range(8):
        t_hh = beat_idx * beat_dur / 2
        start_sample = int((bar_idx * 4 * beat_dur + t_hh) * SR)
        if start_sample >= N:
            continue
        ht = np.arange(N - start_sample) / SR
        hh_env = np.exp(-ht * 30)
        noise = np.random.randn(len(ht))
        noise_hp = np.diff(np.pad(noise, (1, 0))) * hh_env * 0.08
        hihat[start_sample:] += noise_hp

drums = kick + snare + hihat
drums *= 0.85

# ── PAD ──────────────────────────────────────────────────────────────────
log("  Generating pad...")
pad = np.zeros(N)
for bar_idx in range(total_bars):
    chord_name, quality, root = progression[bar_idx % len(progression)]
    freqs = chord_freqs(root + 12, quality)
    start_sample = int(bar_idx * bar_dur * SR)
    bar_t = np.arange(N - start_sample) / SR
    chord = np.zeros(N - start_sample)
    for f in freqs:
        chord += sine(f, bar_t) * 0.3
        chord += sine(f * 2, bar_t) * 0.15
    lfo = 0.5 + 0.5 * np.sin(2 * np.pi * 0.3 * bar_t)
    chord *= lfo * 0.08
    pad[start_sample:] += chord
pad *= 0.6

# ── MIX ──────────────────────────────────────────────────────────────────
log("  Mixing...")
mix_track = (
    bass * 0.9 +
    guitar * 0.7 +
    piano * 0.65 +
    drums * 0.8 +
    pad * 0.4
)

# ── MASTERING ────────────────────────────────────────────────────────────
log("  Mastering...")
mix_track = np.tanh(mix_track * 1.2) / 1.2
peak = np.abs(mix_track).max()
if peak > 0.9:
    mix_track = mix_track * (0.85 / peak)

reverb = np.zeros(N)
delay_ms = [30, 60, 90, 120, 150]
delay_gains = [0.3, 0.2, 0.15, 0.1, 0.05]
for d_ms, g in zip(delay_ms, delay_gains):
    d_samples = int(d_ms * SR / 1000)
    if d_samples < N:
        reverb[d_samples:] += mix_track[:-d_samples] * g
mix_track = mix_track * 0.7 + reverb * 0.3

peak = np.abs(mix_track).max()
target = 10 ** (-1/20)
if peak > 0:
    mix_track = mix_track * (target / peak)

fade_len = int(0.5 * SR)
fade_in = np.linspace(0, 1, fade_len)
fade_out = np.linspace(1, 0, fade_len)
mix_track[:fade_len] *= fade_in
mix_track[-fade_len:] *= fade_out

# ── Save WAV ─────────────────────────────────────────────────────────────
log(f"  Saving WAV to {WAV_PATH}...")
audio_int16 = (mix_track * 32767).astype(np.int16)
wavfile.write(WAV_PATH, SR, audio_int16)
actual_dur = len(audio_int16) / SR
peak_val = np.abs(mix_track).max()
log(f"  Saved: {len(audio_int16)} samples, {actual_dur:.1f}s, peak={peak_val:.3f} ({20*np.log10(peak_val):.1f}dBFS)")

# ── Create Video ─────────────────────────────────────────────────────────
log(f"\nCreating video from audio...")
ffmpeg = None
for path in ["ffmpeg", r"C:\Program Files\FFmpeg\bin\ffmpeg.exe"]:
    if shutil.which(path) or os.path.exists(path):
        ffmpeg = path
        break
if ffmpeg is None:
    log("ERROR: ffmpeg not found!")
    sys.exit(1)
log(f"  Using ffmpeg: {ffmpeg}")

# Use ffmpeg's built-in spectrum visualization
try:
    cmd = [
        ffmpeg, "-y",
        "-i", WAV_PATH,
        "-lavfi",
        "showspectrum=mode=separate:color=channel:slide=scroll:scale=log:"
        "rotation=1:fscale=lin:win_func=hann:size=1280x720:rate=30:legend=0",
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "22",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", "192k",
        "-shortest",
        MP4_PATH,
    ]
    log("  Running ffmpeg showspectrum...")
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if result.returncode != 0:
        log(f"  Error: {result.stderr[-300:]}")
        log("  Falling back to static image + audio...")
        cmd2 = [
            ffmpeg, "-y",
            "-f", "lavfi",
            "-i", f"color=c=0x0d1117:s=1280x720:r=30:d={actual_dur:.2f}:format=yuv420p",
            "-i", WAV_PATH,
            "-c:v", "libx264",
            "-preset", "fast",
            "-crf", "22",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            "-b:a", "192k",
            "-shortest",
            MP4_PATH,
        ]
        result2 = subprocess.run(cmd2, capture_output=True, text=True, timeout=120)
        if result2.returncode != 0:
            log(f"  Fallback failed: {result2.stderr[-300:]}")
            sys.exit(1)
        log("  Created static image + audio video")
    else:
        log("  Spectrum video created!")
except Exception as e:
    log(f"  ffmpeg error: {e}")
    log("  Falling back to static image + audio...")
    cmd2 = [
        ffmpeg, "-y",
        "-f", "lavfi",
        "-i", f"color=c=0x0d1117:s=1280x720:r=30:d={actual_dur:.2f}:format=yuv420p",
        "-i", WAV_PATH,
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "22",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", "192k",
        "-shortest",
        MP4_PATH,
    ]
    result2 = subprocess.run(cmd2, capture_output=True, text=True, timeout=120)
    if result2.returncode != 0:
        log(f"  Fallback failed: {result2.stderr[-300:]}")
        sys.exit(1)
    log("  Created static image + audio video")

# ── Final report ─────────────────────────────────────────────────────────
log(f"\n=== COMPLETE ===")
log(f"Audio:  {WAV_PATH}")
log(f"  Size:    {os.path.getsize(WAV_PATH)/1e6:.1f} MB")
log(f"  Duration: {actual_dur:.1f}s")
log(f"  Format:  {SR}Hz, 16-bit PCM")
log(f"  Peak:    {20*np.log10(peak_val):.1f} dBFS")
if os.path.exists(MP4_PATH):
    log(f"Video:  {MP4_PATH}")
    log(f"  Size:    {os.path.getsize(MP4_PATH)/1e6:.1f} MB")
    result = subprocess.run([ffmpeg, "-i", MP4_PATH], capture_output=True, text=True)
    for line in result.stderr.split('\n'):
        if 'Duration' in line:
            log(f"  Duration: {line.strip()}")
        if 'Audio' in line:
            log(f"  Audio: {line.strip()}")
        if 'Video' in line:
            log(f"  Video: {line.strip()}")
else:
    log("Video:  NOT CREATED")
log(f"Total time: {time.time()-t0:.1f}s")
