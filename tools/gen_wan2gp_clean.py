#!/usr/bin/env python3
"""Generate a video using Wan2GP's pipeline."""
import sys, os
os.chdir("D:/code/Wan2GP")
sys.path.insert(0, "D:/code/Wan2GP")

from pathlib import Path
from shared.api import init

print("Initializing Wan2GP...")
session = init(root=Path('D:/code/Wan2GP'), cli_args=['--attention','sdpa','--profile','4'])
print("Session initialized")

job = session.submit_task({
    'model_type': 'minimax_h3_fl2va_pruned',
    'prompt': 'a beautiful sunset over mountains with clouds',
    'resolution': '448x256',
    'num_inference_steps': 4,
    'video_length': 28,
    'duration_seconds': 2,
    'force_fps': 8,
})

print("Waiting for result...")
result = job.result()
print("Done!")
print("Files:", result.generated_files)
