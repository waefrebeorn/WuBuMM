#!/bin/bash
# build_shared.sh — Build WuBuMM H3 as a shared library for Python ctypes

set -e

export PATH="/c/msys64/mingw64/bin:/c/msys64/usr/bin:$PATH"

echo "Building WuBuMM H3 shared library..."

# Build the C11 engine as a shared library
gcc -O2 -std=c11 -mavx2 -mfma -fPIC -shared \
    -I src \
    src/wubumm_h3block_q8.c \
    src/wubumm_matmul.c \
    src/wubumm_nf4.c \
    src/gemv_int8_fast.c \
    build/h3_transformer_wrapper.c \
    -lm -fopenmp \
    -o build/wubumm_h3.dll \
    -Wl,--out-implib,build/wubumm_h3.lib

echo "Shared library built: build/wubumm_h3.dll"

# Also build a simple test
echo "Building test..."
gcc -O2 -std=c11 -mavx2 -mfma -I src \
    build/h3_pipeline.c \
    build/h3_transformer_wrapper.c \
    src/wubumm_h3block_q8.c \
    src/wubumm_matmul.c \
    src/wubumm_nf4.c \
    src/gemv_int8_fast.c \
    -lm -fopenmp \
    -o build/h3_pipeline.exe

echo "Done!"
