"""ts_emissions.py — windowed ONNX emissions from the Tune Studio sung aligner.

Contract (model card, D:/models/tunestudio/README.md):
  inputs  `audio`  [batch, samples] float32, 16 kHz mono, RAW (not normalised)
  outputs `logits` [batch, frames, >]  CTC pre-softmax
          `hidden` [batch, frames, 1024]
  20 ms per frame (320 samples); run in 30 s windows with 2 s of context and keep each window's middle.

Kept separate from the CTC maths (ts_ctc.py) and from the CLI so each piece has one job.
"""
from __future__ import annotations

import numpy as np
import onnxruntime as ort
import soundfile as sf

FRAME_S = 0.020
HOP = 320


def load_audio_16k(path: str) -> np.ndarray:
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != 16000:
        n = int(round(len(x) * 16000 / sr))
        x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)
    return x


def run_windows(model_dir: str, x: np.ndarray, window_s: float = 30.0,
                context_s: float = 2.0, threads: int = 8) -> tuple[np.ndarray, np.ndarray]:
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    sess = ort.InferenceSession(f"{model_dir}/aligner.onnx", providers=["CPUExecutionProvider"],
                                sess_options=so)
    W, C = int(window_s * 16000), int(context_s * 16000)
    lg_parts, hd_parts = [], []
    for s in range(0, len(x), W):
        s0, s1 = max(0, s - C), min(len(x), s + W + C)
        lg, hd = sess.run(None, {"audio": x[s0:s1][None, :]})
        drop_l = int(round((s - s0) / HOP))
        drop_r = int(round((s1 - min(len(x), s + W)) / HOP))
        hi = lg.shape[1] - drop_r if drop_r else lg.shape[1]
        lg_parts.append(lg[:, drop_l:hi, :])
        hd_parts.append(hd[:, drop_l:hi, :])
    return np.concatenate(lg_parts, axis=1), np.concatenate(hd_parts, axis=1)


def boundary_probs(model_dir: str, hidden: np.ndarray) -> np.ndarray:
    sess = ort.InferenceSession(f"{model_dir}/boundary.onnx", providers=["CPUExecutionProvider"])
    return sess.run(None, {"hidden": hidden.astype(np.float32)})[0][0]


def boundary_peaks(probs: np.ndarray, thr: float = 0.30, min_gap_frames: int = 3) -> list[int]:
    """Local maxima >= thr, keeping the strongest inside min_gap (60 ms at 20 ms frames)."""
    pk = [i for i in range(1, len(probs) - 1)
          if probs[i] >= thr and probs[i] >= probs[i - 1] and probs[i] > probs[i + 1]]
    kept: list[int] = []
    for i in pk:
        if kept and i - kept[-1] < min_gap_frames:
            if probs[i] > probs[kept[-1]]:
                kept[-1] = i
            continue
        kept.append(i)
    return kept
