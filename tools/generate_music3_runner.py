"""Generate 30s music via wubumm_music3.py, writing progress to a log file."""
import subprocess, sys, os, time

python_exe = r"C:\Users\eman5\WuBuMM\.venv_wubumm\Scripts\python.exe"
script = r"C:\Users\eman5\WuBuMM\tools\wubumm_music3.py"
lyrics = """[Verse]
Morning light filtering through the pine
Every quiet street is yours and mine
The world is waking up to something new
And every morning I wake up to you

[Chorus]
Softly the world begins to breathe
Colors blooming underneath the trees
We are dancing in the morning light
Everything about this feels right

[Verse 2]
Golden rays across the kitchen floor
I keep finding reasons to love you more
The coffee warm the radio plays
We are living in the best of days

[Chorus]
Softly the world begins to breathe
Colors blooming underneath the trees
We are dancing in the morning light
Everything about this feels right

[Bridge]
And when the evening comes down slow
We will watch the sky put on its show
Every star a wish we made
Every moment will not fade

[Chorus]
Softly the world begins to breathe
Colors blooming underneath the trees
We are dancing in the morning light
Everything about this feels right

[Outro]
Morning light filtering through the pine
Every quiet street is yours and mine"""

prompt = "Genre: acoustic pop. BPM: 96. Key: C major. Warm and intimate, building gently through each section. Vocals: soft female lead, close and breathy, with stacked harmonies in the chorus. Arrangement: fingerpicked guitar and soft piano throughout; brushed drums and upright bass enter in the chorus; gentle string pad swells in the bridge."

cmd = [
    python_exe, script,
    "--lyrics", lyrics,
    "--prompt", prompt,
    "--duration", "30",
    "--seed", "7",
    "--out", "D:/WuBuMM_build/music_output/music3_30s.wav",
]

env = os.environ.copy()
env.pop('PYTHONPATH', None)

print("Starting music generation...")
t0 = time.time()
proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, cwd=r"C:\Users\eman5\WuBuMM")

log_path = r"C:\Users\eman5\WuBuMM\build\music3_generate.log"
with open(log_path, 'w') as log:
    while True:
        line = proc.stdout.readline()
        if not line and proc.poll() is not None:
            break
        if line:
            decoded = line.decode('utf-8', errors='replace')
            log.write(decoded)
            log.flush()
            sys.stdout.write(decoded)
            sys.stdout.flush()

exit_code = proc.wait()
elapsed = time.time() - t0

print(f"\n\nEXIT CODE: {exit_code}")
print(f"ELAPSED: {elapsed:.1f}s")
print(f"LOG: {log_path}")

# Check output
out = "D:/WuBuMM_build/music_output/music3_30s.wav"
if os.path.exists(out):
    sz = os.path.getsize(out)
    dur = sz / 44100 / 2
    print(f"OUTPUT: {out} ({sz} bytes, ~{dur:.1f}s)")
else:
    print(f"OUTPUT NOT FOUND: {out}")
    # Check log for clues
    if os.path.exists(log_path):
        with open(log_path) as f:
            content = f.read()
            if "Error" in content or "Traceback" in content:
                # Print last 20 lines
                lines = content.split('\n')
                for l in lines[-20:]:
                    print("LOG:", l)
