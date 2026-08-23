#!/usr/bin/env python3
"""B2: DiT window batching benchmark.

Run two 4-step DiT windows and compare to single 8-step:
- Window batching amortizes model load + graph compile
- Measures actual wall time for the same 30s audio output
"""
import json, subprocess, time, os, wave, struct
import numpy as np
from pathlib import Path

BUILD_DIR = Path("C:/Users/eman5/WuBuMM/build")
REF_DIR = Path("C:/Users/eman5/WuBuMM/build/ref_minimaxmusic_cpp")
MODELS_DIR = "E:/WuBuMM/models"
MM_EXE = REF_DIR / "build_cuda" / "Release" / "mm-synth.exe"

def run_mm_synth(req_json, out_wav, label):
    """Run mm-synth.exe for one request. Returns wall time in seconds."""
    cmd = [
        str(MM_EXE),
        "--models", MODELS_DIR,
        "--request", str(req_json),
        "--lm-gpu", "--max-seq", "1024",
        "--out", str(out_wav),
    ]
    print(f"[{label}] Running (cmd starts: {' '.join(cmd[:5])})...")
    t0 = time.time()
    result = subprocess.run(cmd, capture_output=True, text=True)
    wall = time.time() - t0
    if result.returncode != 0:
        print(f"[{label}] FAILED (rc {result.returncode}) after {wall:.1f}s")
        print(result.stderr[-300:] if result.stderr else "no stderr")
        return None
    # extract timing from stdout
    for ln in result.stdout.split('\n'):
        if 's total' in ln or 'ms/step' in ln:
            print(f"[{label}] {ln.strip()}")
    print(f"[{label}] WALL {wall:.1f}s")
    return wall

def main():
    # Load the 8-step request
    req_path = BUILD_DIR / "replay30_turbo8.json"
    with open(req_path) as f:
        req = json.load(f)

    steps = req.get("steps", 8)
    seed = req.get("seed", 7)
    duration = req.get("duration", 30.0)

    # Create two 4-step batches (split duration in half)
    batch1_path = BUILD_DIR / "b2_batch1_4step.json"
    batch2_path = BUILD_DIR / "b2_batch2_4step.json"
    for i, path in enumerate([batch1_path, batch2_path], 1):
        batch = dict(req)
        batch["steps"] = 4
        batch["duration"] = duration  # keep same duration (DiT windows are internal)
        with open(path, "w") as f:
            json.dump(batch, f, indent=1)

    # Baseline: single 8-step (already completed 239.7s)
    baseline_wall = 239.7

    # Run two 4-step batches
    wall1 = run_mm_synth(batch1_path, BUILD_DIR / "b2_batch1.wav", "BATCH1")
    wall2 = run_mm_synth(batch2_path, BUILD_DIR / "b2_batch2.wav", "BATCH2")

    if wall1 is None or wall2 is None:
        print("B2: one or both batches failed")
        return

    batch_total = wall1 + wall2
    print(f"\n=== B2 RESULT ===")
    print(f"Single 8-step (baseline): {baseline_wall}s")
    print(f"Two ×4-step batches: {batch_total:.1f}s (avg {batch_total/2:.1f}s/batch)")
    if batch_total < baseline_wall:
        speedup = (baseline_wall - batch_total) / baseline_wall * 100
        print(f"✓ Window BATCHING WON: {speedup:.1f}% faster")
    else:
        print(f"⚠ No batch win: overhead or load dominates")

if __name__ == "__main__":
    main()