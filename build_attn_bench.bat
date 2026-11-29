@echo off
set PATH=C:\Windows\System32;C:\Windows
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat" x64
if errorlevel 1 exit /b 1
"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin\nvcc.exe" -O3 -arch=sm_75 -ccbin "C:/Program Files/Microsoft Visual Studio/2022/Community/VC/Tools/MSVC/14.42.34433/bin/Hostx64/x64/cl.exe" -o build\bench_tiled.exe cuda_h3_attn_tiled.cu
if errorlevel 1 exit /b 1
if errorlevel 1 exit /b 1
echo BUILD OK
