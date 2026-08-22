"""Generate 30s music + video. Direct execution script."""
import os, sys, time
os.environ.pop('PYTHONPATH', None)

print('Starting music+video generation...', flush=True)
t0 = time.time()

# Use subprocess to run the generation
import subprocess
result = subprocess.run(
    [r"C:\Users\eman5\WuBuMM\.venv_wubumm\Scripts\python.exe",
     r"C:\Users\eman5\WuBuMM\tools\music3_generate_and_video.py"],
    env=os.environ,
    capture_output=True,
    text=True,
    cwd=r"C:\Users\eman5\WuBuMM",
    timeout=900,
)

print(result.stdout[-3000:] if result.stdout else "NO STDOUT")
if result.stderr:
    print("STDERR:", result.stderr[-1000:])
print(f"Exit code: {result.returncode}")
print(f"Total time: {time.time()-t0:.1f}s")
