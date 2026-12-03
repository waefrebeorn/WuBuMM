#!/bin/bash
# Build the wmma flash-attention bench. MSVC env must be entered first: nvcc shells out to cl.exe.
# Usage: bash build_flash_attn.sh [extra nvcc flags]
set -u
VS="C:/Program Files/Microsoft Visual Studio/2022/Community"
VCVARS="$VS/VC/Auxiliary/Build/vcvars64.bat"
cd "D:/WuBu/WuBuMM" || exit 1
cmd //c "\"$VCVARS\" >nul 2>&1 && nvcc -O3 -arch=sm_75 -DH3FLASH_MAIN -o build\\bench_attn_flash.exe cuda_h3_attn_flash.cu cuda_h3_attn_tiled.cu"
rc=$?
echo "nvcc rc=$rc"
ls -la build/bench_attn_flash.exe 2>/dev/null | awk '{print $5, $9}'
exit $rc
