"""Run the engine on a big geometry and record the real peak working set.

Why: the 480x832 take (5,078 tokens) died silently (rc=15) after block 0 while 216 tokens runs
happily. The suspicion is a memory wall rather than a code bug -- weights are 19.27 GB of int8 held
resident, plus 1.38 GB of per-token scratch at this size -- so measure it instead of guessing.
"""
import subprocess
import sys
import time

import psutil

cmd = ["./build/wubumm_h3_engine.exe", "build/_dummy_text5120.f32", "build/_smoke_480x832.f32",
       "1", "832", "480"]
env = {"H3_LATENT_T": "13", "PATH": "/c/msys64/mingw64/bin:/usr/bin:/bin"}
import os
env = {**os.environ, "H3_LATENT_T": "13"}

t0 = time.time()
p = subprocess.Popen(cmd, stdout=open("build/_run_480.log", "w"), stderr=subprocess.STDOUT, env=env)
proc = psutil.Process(p.pid)
peak = 0
peak_avail = 0
try:
    while p.poll() is None:
        try:
            rss = proc.memory_info().rss
            if rss > peak:
                peak = rss
            vm = psutil.virtual_memory()
            if vm.available > peak_avail:
                peak_avail = vm.available
        except psutil.NoSuchProcess:
            break
        time.sleep(0.5)
finally:
    p.wait()

print(f"rc={p.returncode}  wall={time.time() - t0:.1f}s")
print(f"peak RSS {peak / 2**30:.2f} GB,  most-free-RAM-seen {peak_avail / 2**30:.2f} GB")
with open("build/_run_480.log") as fh:
    tail = fh.read().splitlines()[-6:]
print("\n".join(tail))
sys.exit(0 if p.returncode == 0 else 1)
