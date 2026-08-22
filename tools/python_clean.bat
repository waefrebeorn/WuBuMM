@echo off
REM Run Python with Hermes paths removed so our venv works correctly
set PYTHONPATH=
set PYTHONHOME=
set PATH=C:\Users\eman5\AppData\Roaming\uv\python\cpython-3.11.15-windows-x86_64-none;C:\Users\eman5\AppData\Roaming\uv\python\cpython-3.11.15-windows-x86_64-none\Scripts;C:\Users\eman5\WuBuMM\.venv_wubumm\Scripts;%PATH%
C:\Users\eman5\WuBuMM\.venv_wubumm\Scripts\python.exe %*
