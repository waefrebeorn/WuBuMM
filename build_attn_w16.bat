@echo off
set PATH=C:\Windows\System32;C:\Windows
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat" x64
if errorlevel 1 exit /b 1
"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin\nvcc.exe" -O3 -arch=sm_75 -DH3T_NO_MAIN -DH3T_WARPS=16 -ccbin "C:/Program Files/Microsoft Visual Studio/2022/Community/VC/Tools/MSVC/14.42.34433/bin/Hostx64/x64/cl.exe" -o build\bench_w16.exe tests\bench_attn_variants.cu cuda_h3_attn_tiled.cu cuda_h3_attn.cu -lcublas
if errorlevel 1 exit /b 1
if errorlevel 1 exit /b 1
echo BUILD OK W16
