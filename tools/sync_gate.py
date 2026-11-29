#!/usr/bin/env python3
"""sync_gate.py — measure how late/early the MOUTH runs against the AUDIO.

Why this exists: the house music-video engine's sync story is currently "generate, then
time-warp the picture so the sung words land on the song's words". Before that can be
called better or worse, the offset has to be a NUMBER. This tool produces it, per clip.

Two independent measurements:

1. ONSET PAIRS — speech onsets detected in the audio (RMS rise, 10 ms hop) vs mouth-open
   events detected in the picture (MediaPipe face landmarks 13/14 over 33/263, i.e. the
   mouth-aspect-ratio). For each audio onset, the nearest mouth event within ±max-lag is
   paired; offset = mouth_time - audio_time. Positive = the mouth is LATE.
2. TRAIN CROSS-CORRELATION — the whole onset train vs the whole mouth-event train on a
   10 ms grid, best lag over ±max-lag. Independent of pairing luck.

Validation gate (per the plan in docs/wubutv/AUDIO_DRIVEN_TIMING.md): on a clip whose
picture and audio were generated together, the median |offset| must be small and the sign
stable. That is what makes it usable as a baseline for the prompt-steered pipeline.

Usage:
  python tools/sync_gate.py CLIP.mp4 [--t0 0] [--t1 0] [--max-lag-ms 400] [--json out.json]
  python tools/sync_gate.py --batch DIR --limit 4

Needs: opencv-python, mediapipe (FaceLandmarker + face_landmarker.task), numpy, soundfile,
ffmpeg/ffprobe on PATH (or C:/msys64/mingw64/bin).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HOP_S = 0.010          # 10 ms analysis grid
WIN_S = 0.025
ONSET_DB = 6.0         # rise that counts as a speech onset
ONSET_GAP_S = 0.080    # minimum spacing between onsets
LIP_TOP, LIP_BOT = 13, 14
EYE_L, EYE_R = 33, 263


def find_tool(name: str) -> str:
    p = shutil.which(name)
    if p:
        return p
    for cand in (rf"C:/msys64/mingw64/bin/{name}.exe", rf"C:/msys64/usr/bin/{name}.exe"):
        if os.path.exists(cand):
            return cand
    raise SystemExit(f"{name} not found on PATH")


def probe_duration(path: str) -> float:
    out = subprocess.run(
        [find_tool("ffprobe"), "-v", "error", "-show_entries", "format=duration",
         "-of", "default=nw=1:nk=1", path],
        capture_output=True, text=True, check=True).stdout.strip()
    return float(out)


def extract_audio(path: str, t0: float, dur: float, wav: str) -> None:
    subprocess.run(
        [find_tool("ffmpeg"), "-y", "-v", "error", "-ss", f"{t0:.3f}", "-t", f"{dur:.3f}",
         "-i", path, "-vn", "-ac", "1", "-ar", "16000", "-f", "wav", wav],
        check=True)


def speech_onsets(wav: str) -> tuple[np.ndarray, np.ndarray]:
    """Spectral-flux onsets. RMS-rise detection under-counts continuous speech
    (a talking head produces almost no 6 dB floor-to-peak steps), so the driver
    here is positive spectral flux with an adaptive local threshold."""
    import soundfile as sf
    x, sr = sf.read(wav, dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    n = max(2, int(WIN_S * sr))
    hop = max(1, int(HOP_S * sr))
    frames = 1 + max(0, (len(x) - n) // hop)
    win = np.hanning(n).astype(np.float32)
    mags = np.empty((frames, n // 2 + 1), dtype=np.float32)
    for i in range(frames):
        seg = x[i * hop:i * hop + n] * win
        mags[i] = np.abs(np.fft.rfft(seg))
    flux = np.zeros(frames, dtype=np.float32)
    if frames > 1:
        d = np.diff(mags, axis=0)
        flux[1:] = np.maximum(d, 0.0).sum(axis=1)
    # adaptive threshold: local median (≈200 ms) * 1.4 + small floor
    w = max(3, int(round(0.200 / HOP_S)) | 1)
    pad = w // 2
    padded = np.pad(flux, pad, mode="edge")
    local = np.array([np.median(padded[i:i + w]) for i in range(frames)], dtype=np.float32)
    thr = local * 1.4 + 1e-3
    onsets, last = [], -1e9
    for i in range(1, frames - 1):
        t = i * HOP_S
        if flux[i] > thr[i] and flux[i] >= flux[i - 1] and flux[i] > flux[i + 1] and (t - last) >= ONSET_GAP_S:
            onsets.append(t)
            last = t
    return np.array(onsets, dtype=np.float64), flux


def mouth_curve(video: str, t0: float, dur: float, model: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (times, mar, fps). Empty arrays when no face is found."""
    import cv2
    import mediapipe as mp
    from mediapipe.tasks import python as mpt
    from mediapipe.tasks.python import vision

    opts = vision.FaceLandmarkerOptions(
        base_options=mpt.BaseOptions(model_asset_path=model),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
    )
    landmarker = vision.FaceLandmarker.create_from_options(opts)

    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    t, mar = [], []
    f0 = int(round(t0 * fps))
    f1 = int(round((t0 + dur) * fps))
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx >= f0 and idx < f1:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts = int((idx / fps) * 1000)
            res = landmarker.detect_for_video(img, ts)
            if res.face_landmarks:
                lm = res.face_landmarks[0]
                h = frame.shape[0]
                a = np.array([lm[LIP_TOP].x * frame.shape[1], lm[LIP_TOP].y * h])
                b = np.array([lm[LIP_BOT].x * frame.shape[1], lm[LIP_BOT].y * h])
                e1 = np.array([lm[EYE_L].x * frame.shape[1], lm[EYE_L].y * h])
                e2 = np.array([lm[EYE_R].x * frame.shape[1], lm[EYE_R].y * h])
                denom = float(np.linalg.norm(e1 - e2)) + 1e-6
                t.append(idx / fps - t0)
                mar.append(float(np.linalg.norm(a - b) / denom))
        idx += 1
    cap.release()
    landmarker.close()
    return np.array(t), np.array(mar), np.array([fps])


def mouth_events(t: np.ndarray, mar: np.ndarray) -> np.ndarray:
    if len(mar) < 3:
        return np.array([])
    med = float(np.median(mar))
    sd = float(np.std(mar)) or 1e-6
    thr = med + 0.5 * sd
    ev, last = [], -1e9
    for i in range(1, len(mar) - 1):
        if mar[i] > thr and mar[i] >= mar[i - 1] and mar[i] > mar[i + 1] and (t[i] - last) >= 0.060:
            ev.append(float(t[i]))
            last = float(t[i])
    return np.array(ev)


def pair(a_onsets: np.ndarray, m_events: np.ndarray, max_lag: float) -> list[float]:
    out = []
    for a in a_onsets:
        if len(m_events) == 0:
            break
        i = int(np.argmin(np.abs(m_events - a)))
        d = float(m_events[i] - a)
        if abs(d) <= max_lag:
            out.append(d)
    return out


def train_lag(a_onsets: np.ndarray, m_events: np.ndarray, max_lag: float) -> float | None:
    if len(a_onsets) < 2 or len(m_events) < 2:
        return None
    grid = np.arange(-max_lag, max_lag + HOP_S, HOP_S)
    a_tr = np.zeros(len(grid))
    best, best_lag = -1.0, None
    for k, lag in enumerate(grid):
        s = 0.0
        for m in m_events:
            d = np.abs(a_onsets - (m - lag))
            s += float(np.exp(-(d ** 2) / (2 * 0.020 ** 2)).sum())
        if s > best:
            best, best_lag = s, float(lag)
    return best_lag


def envelope_lag(audio_wav: str, t: np.ndarray, mar: np.ndarray, max_lag: float):
    """Primary measurement: cross-correlate the AUDIO AMPLITUDE ENVELOPE with the
    MOUTH-OPENNESS curve on the shared 10 ms grid. Robust where event pairing is not —
    speech has more onsets than visible mouth openings, so nearest-neighbour pairing
    reports pairing noise, while the envelope correlation reports the actual lag."""
    import soundfile as sf
    x, sr = sf.read(audio_wav, dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    hop = int(HOP_S * sr)
    n = len(x) // hop
    env = np.array([np.sqrt(np.mean(x[i * hop:(i + 1) * hop] ** 2) + 1e-12) for i in range(n)])
    env = 20.0 * np.log10(env)
    tt = np.arange(len(t)) * HOP_S
    grid = np.arange(0, min(len(env) * HOP_S, tt[-1] if len(tt) else 0), HOP_S)
    if len(grid) < 20 or len(t) < 3:
        return None, None
    m = np.interp(grid, t, mar)
    a = np.interp(grid, np.arange(len(env)) * HOP_S, env)

    def detrend(sig: np.ndarray, win_s: float = 0.300) -> np.ndarray:
        w = max(3, int(round(win_s / HOP_S)) | 1)
        p = w // 2
        padded = np.pad(sig, p, mode="edge")
        base = np.array([np.mean(padded[i:i + w]) for i in range(len(sig))])
        return sig - base

    m = detrend(m)
    a = detrend(a)
    m = (m - m.mean()) / (m.std() + 1e-9)
    a = (a - a.mean()) / (a.std() + 1e-9)
    best_c, best_lag = -2.0, None
    for k in range(-int(max_lag / HOP_S), int(max_lag / HOP_S) + 1):
        if k >= 0:
            mm, aa = m[k:], a[:len(a) - k]
        else:
            mm, aa = m[:len(m) + k], a[-k:]
        if len(mm) < 20:
            continue
        c = float(np.mean(mm * aa))
        if c > best_c:
            best_c, best_lag = c, k * HOP_S
    return best_lag, best_c


def analyse(video: str, t0: float, t1: float, model: str, max_lag: float) -> dict:
    total = probe_duration(video)
    dur = (t1 - t0) if t1 > t0 else total - t0
    tmp = Path(tempfile.mkdtemp()) / "a.wav"
    extract_audio(video, t0, dur, str(tmp))
    a_onsets, flux = speech_onsets(str(tmp))
    t, mar, fps = mouth_curve(video, t0, dur, model)
    m_ev = mouth_events(t, mar)
    offs = pair(a_onsets, m_ev, max_lag)
    env_lag, env_corr = envelope_lag(str(tmp), t, mar, max_lag) if len(mar) else (None, None)
    res = {
        "clip": video,
        "window_s": [round(t0, 3), round(t0 + dur, 3)],
        "fps": float(fps[0]) if len(fps) else None,
        "speech_onsets": len(a_onsets),
        "face_frames": int(len(t)),
        "mouth_events": int(len(m_ev)),
        "paired": len(offs),
        "env_lag_ms": None if env_lag is None else round(env_lag * 1000, 1),
        "env_corr": None if env_corr is None else round(env_corr, 3),
    }
    if offs:
        arr = np.array(offs)
        res.update({
            "offset_median_ms": round(float(np.median(arr)) * 1000, 1),
            "offset_mad_ms": round(float(np.median(np.abs(arr - np.median(arr)))) * 1000, 1),
            "abs_offset_median_ms": round(float(np.median(np.abs(arr))) * 1000, 1),
            "within_1_frame_frac": round(float(np.mean(np.abs(arr) <= 1 / (res["fps"] or 24))), 3),
        })
    res["train_best_lag_ms"] = (lambda v: None if v is None else round(v * 1000, 1))(
        train_lag(a_onsets, m_ev, max_lag))
    return res


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("video", nargs="?")
    ap.add_argument("--batch", help="directory of clips")
    ap.add_argument("--limit", type=int, default=4)
    ap.add_argument("--t0", type=float, default=0.0)
    ap.add_argument("--t1", type=float, default=0.0)
    ap.add_argument("--max-lag-ms", type=float, default=400.0)
    ap.add_argument("--model", default=str(Path(__file__).resolve().parents[1] / "models/mediapipe/face_landmarker.task"))
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)

    clips = []
    if a.batch:
        for f in sorted(os.listdir(a.batch)):
            if f.lower().endswith(".mp4"):
                clips.append(os.path.join(a.batch, f))
            if len(clips) >= a.limit:
                break
    elif a.video:
        clips = [a.video]
    else:
        ap.error("give a clip or --batch DIR")

    rows = []
    for c in clips:
        try:
            r = analyse(c, a.t0, a.t1, a.model, a.max_lag_ms / 1000.0)
        except Exception as e:               # a broken clip must not kill the batch
            r = {"clip": c, "error": f"{type(e).__name__}: {e}"}
        rows.append(r)
        print(json.dumps(r))

    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=2), encoding="utf-8")
        print(f"wrote {a.json}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
