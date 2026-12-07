@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat" x64 >nul
"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin\nvcc.exe" -O3 -arch=sm_75 %* -o build\bench_cuda_h3_attn.exe tools\bench_cuda_h3_attn.cu -lcublas
echo CUDA_BENCH_BUILD_OK
