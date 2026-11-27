@echo off
REM build_f16attn.bat - compile-check the f16 attention variant only (no GPU, no run).
set PATH=C:\Windows\System32;C:\Windows
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat" x64
if errorlevel 1 exit /b 1
set INCLUDE=%INCLUDE%;C:\VulkanSDK\1.4.357.0\Include
"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin\nvcc.exe" -O3 -arch=sm_75 -ccbin "C:/Program Files/Microsoft Visual Studio/2022/Community/VC/Tools/MSVC/14.42.34433/bin/Hostx64/x64/cl.exe" -DH3T_NO_MAIN -c -o build\f16attn_test.obj cuda_h3_attn_tiled.cu
if errorlevel 1 exit /b 1
echo NVCC COMPILE OK
