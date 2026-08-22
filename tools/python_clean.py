#!/usr/bin/env python3
"""Run Python with clean path — no Hermes interference."""
import subprocess
import sys
import os

# Clean environment
env = os.environ.copy()
# Remove Hermes paths
env.pop('PYTHONPATH', None)
env.pop('PYTHONHOME', None)
# Remove Hermes from PATH
path_parts = env.get('PATH', '').split(';')
path_parts = [p for p in path_parts if 'hermes' not in p.lower()]
env['PATH'] = ';'.join(path_parts)

# Run our venv python
venv_python = r'C:\Users\eman5\WuBuMM\.venv_wubumm\Scripts\python.exe'
sys.exit(subprocess.call([venv_python] + sys.argv[1:], env=env))
