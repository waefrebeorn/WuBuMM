@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat" x64 >nul
set LIB=%LIB%;C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\lib\x64
cl /O2 /std:c++17 /I . /Fe:build\replay_cuda_attn.exe tools\replay_cuda_attn.cpp build\cuda_h3_attn.obj /link cudart.lib cublas.lib
echo REPLAY_BUILD_OK
