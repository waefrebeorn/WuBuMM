#!/usr/bin/env bash
# Build the WuBuMM H3 denoise engine (the one h3_take drives).
# Recovered from the ad-hoc link: the stale build_h3_engine.bat compiles a single file and cannot
# link (it is missing the graph, hive, gemv and now the rope modules).
set -euo pipefail
cd "$(dirname "$0")"
export PATH="/c/msys64/mingw64/bin:$PATH"
cc -std=c11 -O2 -mavx2 -mfma -fopenmp -static -o build/wubumm_h3_engine.exe \
    src/wubumm_h3_engine.c \
    src/wubumm_h3block_q8.c \
    src/wubumm_graph.c \
    src/wubumm_revolver.c \
    src/gemv_int8_fast.c \
    src/wubumm_h3_rope.c \
    src/wubumm_h3_rope_tables.c \
    src/wubumm_h3_convrot.c \
    src/wubumm_h3_time.c \
    -lm
echo "built build/wubumm_h3_engine.exe"
