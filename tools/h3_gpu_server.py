#!/usr/bin/env python3
"""
WuBu H3 GPU Persistent Generation Server
========================================
Keeps Wan2GP session + model loaded in memory.
Accepts generation jobs via stdin (one JSON line per job).
Outputs results to stdout (one JSON line per result).

PROTOCOL:
  Input:  {"prompt": "...", "resolution": "720x480", "steps": 4, "frames": 49, "duration": 5, "fps": 24, "seed": -1}
  Output: {"status": "ok", "file": "path/to/video.mp4", "time": 123.4, "seed": 564026542}
          {"status": "error", "message": "..."}

USAGE:
  python h3_gpu_server.py
  echo '{"prompt":"A cat","resolution":"720x480"}' | python h3_gpu_server.py

COMMANDS (special):
  ping -> {"status": "pong", "uptime": 123.4}
  quit -> exits
"""

import sys
import json
import time
import os
import signal
from pathlib import Path

WAN2GP_ROOT = Path("D:/code/Wan2GP")
sys.path.insert(0, str(WAN2GP_ROOT))

# Global session reference
session = None
start_time = None
job_count = 0
total_gen_time = 0.0

def init_session():
    """Initialize Wan2GP session (one-time 8-min cost)."""
    global session, start_time
    from shared.api import init

    print("[SERVER] Initializing Wan2GP session (first load ~8 min)...", file=sys.stderr, flush=True)
    t0 = time.time()
    session = init(
        root=WAN2GP_ROOT,
        cli_args=["--attention", "sdpa", "--profile", "4"],
        console_output=False
    )
    t1 = time.time()
    start_time = time.time()
    print(f"[SERVER] Session ready in {t1-t0:.1f}s", file=sys.stderr, flush=True)
    print(f"[SERVER] Model pinned — subsequent jobs skip loading", file=sys.stderr, flush=True)

def submit_job(job):
    """Submit a generation job and return result."""
    global job_count, total_gen_time

    prompt = job.get("prompt", "")
    resolution = job.get("resolution", "720x480")
    steps = job.get("steps", 4)
    frames = job.get("frames", 49)
    duration = job.get("duration", 5)
    fps = job.get("fps", 24)
    seed = job.get("seed", -1)

    settings = {
        "model_type": "minimax_h3_fl2va_pruned",
        "prompt": prompt,
        "resolution": resolution,
        "num_inference_steps": steps,
        "video_length": frames,
        "duration_seconds": duration,
        "force_fps": fps,
    }

    print(f"[SERVER] Job #{job_count+1}: {prompt[:50]} ({resolution}, {steps} steps, {frames} frames)",
          file=sys.stderr, flush=True)

    try:
        t0 = time.time()
        task = session.submit_task(settings)
        result = task.result()
        dt = time.time() - t0
        job_count += 1
        total_gen_time += dt

        if result.success and result.generated_files:
            print(json.dumps({
                "status": "ok",
                "file": result.generated_files[0],
                "time": round(dt, 1),
                "job": job_count
            }))
        else:
            errors = [e.message for e in (result.errors or [])]
            print(json.dumps({"status": "error", "message": "; ".join(errors) or "unknown"}))
    except Exception as e:
        print(json.dumps({"status": "error", "message": str(e)}))

    sys.stdout.flush()

def main():
    init_session()

    print(f"[SERVER] Ready for jobs (JSON lines on stdin)", file=sys.stderr, flush=True)
    print(json.dumps({"status": "ready", "model": "minimax_h3_fl2va_pruned", "profile": 4}))
    sys.stdout.flush()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue

        if line.lower() == "quit":
            print(json.dumps({"status": "bye", "jobs": job_count, "avg_time": round(total_gen_time/max(job_count,1), 1)}))
            sys.stdout.flush()
            break

        if line.lower() == "ping":
            uptime = time.time() - start_time if start_time else 0
            print(json.dumps({"status": "pong", "uptime": round(uptime, 1), "jobs": job_count}))
            sys.stdout.flush()
            continue

        try:
            job = json.loads(line)
        except json.JSONDecodeError as e:
            print(json.dumps({"status": "error", "message": f"Invalid JSON: {e}"}))
            sys.stdout.flush()
            continue

        submit_job(job)

if __name__ == "__main__":
    main()
