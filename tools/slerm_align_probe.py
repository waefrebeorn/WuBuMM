#!/usr/bin/env python3
"""slerm_align_probe.py — does the sung-lyric aligner actually hear our vocal?

Contract (from the model card, D:/models/tunestudio/README.md):
  aligner.onnx : input  `audio`  [batch, samples] float32, 16 kHz mono, RAW (not normalised)
                 output `logits` [batch, frames, 31] CTC (pre-softmax)
                        `hidden` [batch, frames, 1024]
                 20 ms per frame (320 samples)
  boundary.onnx: input  `hidden` [1, frames, 1024]  (whole song, windows joined)
                 output `probs`  [1, frames]        P(syllable start) per frame

Stage 1 of the check is a greedy CTC decode: if the model cannot even produce the sung words, forced
alignment over them is pointless and no grid should be claimed. Stage 2 reports the boundary head's peak
statistics on the same frames.

Usage:
  python tools/slerm_align_probe.py --audio build/obama/analysis/vocals_16k.wav --dir D:/models/tunestudio
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import onnxruntime as ort
import soundfile as sf

VOCAB = {"'": 28, "</s>": 2, "<blank>": 0, "<pad>": 1, "<unk>": 3,
         "a": 4, "b": 20, "c": 23, "d": 16, "e": 6, "f": 27, "g": 17, "h": 18, "i": 5,
         "j": 25, "k": 14, "l": 15, "m": 13, "n": 7, "o": 8, "p": 21, "q": 29, "r": 12,
         "s": 11, "t": 10, "u": 9, "v": 24, "w": 22, "x": 30, "y": 19, "z": 26}
ID2CH = {v: k for k, v in VOCAB.items() if not k.startswith("<")}


def load_audio(path: str) -> np.ndarray:
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != 16000:
        # cheap linear resample is fine for a probe; the real harness will match the reference tool
        n = int(round(len(x) * 16000 / sr))
        x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)
    return x


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", required=True)
    ap.add_argument("--dir", default="D:/models/tunestudio")
    ap.add_argument("--window-s", type=float, default=30.0)
    ap.add_argument("--context-s", type=float, default=2.0)
    a = ap.parse_args(argv)

    x = load_audio(a.audio)
    print(f"audio {len(x)} samples ({len(x)/16000:.2f}s)")

    so = ort.SessionOptions()
    so.intra_op_num_threads = 8
    aligner = ort.InferenceSession(f"{a.dir}/aligner.onnx", providers=["CPUExecutionProvider"], sess_options=so)
    print("aligner inputs:", [(i.name, i.shape, i.type) for i in aligner.get_inputs()])
    print("aligner outputs:", [(o.name, o.shape) for o in aligner.get_outputs()])

    W = int(a.window_s * 16000)
    C = int(a.context_s * 16000)
    logits_parts, hidden_parts = [], []
    starts = list(range(0, len(x), W)) or [0]   # every window, not 'while a full W fits'
    for ci, s in enumerate(starts):
        s0 = max(0, s - C)
        s1 = min(len(x), s + W + C)
        seg = x[s0:s1][None, :]
        lg, hd = aligner.run(None, {"audio": seg})
        # keep only the middle window, dropping the context frames
        drop_l = int(round((s - s0) / 320))
        drop_r = int(round((s1 - (s + W)) / 320))
        fr = lg.shape[1]
        lo, hi = drop_l, fr - drop_r if drop_r else fr
        logits_parts.append(lg[:, lo:hi, :])
        hidden_parts.append(hd[:, lo:hi, :])
        print(f"  window {ci+1}/{len(starts)}: in {seg.shape[1]} samples -> {fr} frames, kept {hi-lo}")
    logits = np.concatenate(logits_parts, axis=1)
    hidden = np.concatenate(hidden_parts, axis=1)
    print(f"logits {logits.shape}  hidden {hidden.shape}  frame_s={len(x)/16000/logits.shape[1]:.4f}")

    # greedy CTC decode with word gaps from long blank runs
    best = logits[0].argmax(axis=1)
    blank = VOCAB["<blank>"]
    out, prev, gap = [], -1, 0
    for t, k in enumerate(best):
        if k == blank:
            gap += 1
            if gap > 12 and out and out[-1] != " ":
                out.append(" ")
            continue
        gap = 0
        if k != prev:
            out.append(ID2CH.get(int(k), "?"))
        prev = k
    text = "".join(out).strip()
    print("greedy decode:", text[:400])

    # boundary head on the joined hidden states
    bnd = ort.InferenceSession(f"{a.dir}/boundary.onnx", providers=["CPUExecutionProvider"])
    probs = bnd.run(None, {"hidden": hidden.astype(np.float32)})[0][0]
    pk = [i for i in range(1, len(probs) - 1)
          if probs[i] >= 0.3 and probs[i] >= probs[i-1] and probs[i] > probs[i+1]]
    # enforce min 60 ms spacing, keep strongest
    kept = []
    for i in pk:
        if kept and i - kept[-1] < 3:
            if probs[i] > probs[kept[-1]]:
                kept[-1] = i
            continue
        kept.append(i)
    f = 20.0
    iv = np.diff([k * f for k in kept]) if len(kept) > 1 else np.array([0.0])
    print(f"syllable-start peaks {len(kept)}  interval mean {iv.mean()/1000:.3f}s sd {iv.std()/1000:.3f}s")
    print("  first peaks:", " ".join(f"{(k*f)/1000:.2f}" for k in kept[:10]))

    json.dump({"frames": int(logits.shape[1]), "frame_ms": 20, "greedy": text,
               "peaks": len(kept), "peak_interval_mean_s": float(iv.mean() / 1000), "peak_interval_sd_s": float(iv.std() / 1000),
               "first_peaks_s": [round(k * f / 1000, 2) for k in kept[:20]]},
              open("build/obama/ALIGN_PROBE.json", "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
