#!/bin/bash
# Build the wmma flash-attention bench without vcvars: set the MSVC/Windows-Kits env directly.
# nvcc shells out to cl.exe, which needs INCLUDE/LIB/PATH from the VS2022 toolchain.
set -u
MSVC="C:/Program Files/Microsoft Visual Studio/2022/Community/VC/Tools/MSVC/14.42.34433"
KITS="C:/Program Files (x86)/Windows Kits/10"
KVER="10.0.22621.0"
export PATH="$MSVC/bin/Hostx64/x64:$PATH"
export INCLUDE="$MSVC/include;$KITS/Include/$KVER/ucrt;$KITS/Include/$KVER/shared;$KITS/Include/$KVER/um"
export LIB="$MSVC/lib/x64;$KITS/Lib/$KVER/ucrt/x64;$KITS/Lib/$KVER/um/x64"
cd "D:/WuBu/WuBuMM" || exit 1
nvcc -O3 -arch=sm_75 -ccbin "$MSVC/bin/Hostx64/x64" -DH3FLASH_MAIN -DH3T_NO_MAIN \
     -o build/bench_attn_flash.exe cuda_h3_attn_flash.cu cuda_h3_attn_tiled.cu
rc=$?
echo "nvcc rc=$rc"
ls -la build/bench_attn_flash.exe 2>/dev/null | awk '{print $5, $9}'
exit $rc
