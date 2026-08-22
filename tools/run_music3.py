"""Invoke the music generation directly via Python, not through bash."""
import subprocess, sys, os
python_exe = r"C:\Users\eman5\WuBuMM\.venv_wubumm\Scripts\python.exe"
script = r"C:\Users\eman5\WuBuMM\tools\generate_music3_direct.py"
env = os.environ.copy()
env.pop('PYTHONPATH', None)
result = subprocess.run(
    [python_exe, script],
    env=env,
    capture_output=True,
    text=True,
    cwd=r"C:\Users\eman5\WuBuMM",
)
print("STDOUT:", result.stdout[-2000:] if result.stdout else "")
print("STDERR:", result.stderr[-2000:] if result.stderr else "")
print("EXIT:", result.returncode)
