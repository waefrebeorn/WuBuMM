@echo off
setlocal
set PYTHONPATH=
set PYTHONHOME=
set VIRTUAL_ENV=
set PATH=D:\code\Wan2GP\.venv_win\Scripts;C:\Windows\system32;C:\Windows;C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin
D:\code\Wan2GP\.venv_win\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0))"
endlocal
