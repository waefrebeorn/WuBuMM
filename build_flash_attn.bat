@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
cd /d D:\WuBu\WuBuMM
nvcc -O3 -arch=sm_75 -DH3FLASH_MAIN -o build\bench_attn_flash.exe cuda_h3_attn_flash.cu cuda_h3_attn_tiled.cu
echo NVCC_RC=%ERRORLEVEL%
