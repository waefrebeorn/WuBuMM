#!/usr/bin/env bash
# WuBuMM native C11 build + test (Windows MSYS2).
# Usage:
#   bash build_c11.sh            # build kernels to .o
#   bash build_c11.sh test       # build + run all unit tests
#   bash build_c11.sh diff       # differential kernel tests (fast, ~1s)
#   bash build_c11.sh bench      # benchmark kernels (F32 vs BF16 vs OMP)
#   bash build_c11.sh real       # full 8B model + flow-block on real weights
#   bash build_c11.sh all        # everything
set -e
export PATH="/c/msys64/mingw64/bin:/c/msys64/usr/bin:$PATH"
export TMP="$(pwd)/build/tmp" TEMP="$(pwd)/build/tmp" TMPDIR="$(pwd)/build/tmp"
mkdir -p build/tmp

# Zen 2 (Ryzen 5 3600): AVX2 256-bit, NO AVX-512.
# NOTE: -mavx2 -mfma causes NaN in DAV encoder (FMA state corruption on Windows MSYS2).
# Use -O2 without AVX2 for DAV, AVX2 for other kernels.
CFLAGS="-Wall -Wextra -std=c11 -O2 -fopenmp -I src -g"
CFLAGS_AVX2="-Wall -Wextra -std=c11 -O2 -ffast-math -funroll-loops -ftree-vectorize -mavx2 -mfma -fopenmp -I src -g"
LDLIBS="-lm -fopenmp"

SRC="src/wubumm_nf4.c src/wubumm_h3norm.c src/wubumm_mmrope.c src/wubumm_patchembed.c src/wubumm_matmul.c src/wubumm_rmsnorm.c src/wubumm_folded.c src/wubumm_gqa.c src/wubumm_qwen3.c src/wubumm_flowblock.c src/wubumm_flowmodel.c src/wubumm_sampler.c src/wubumm_h3block.c src/wubumm_q2k.c src/wubumm_fused.c src/wubumm_teacache.c src/wubumm_q2k_simd.c src/wubumm_repack.c src/wubumm_snake.c src/wubumm_music3.c src/wubumm_vocoder.c src/wubumm_q2k_fast.c src/wubumm_gguf.c src/wubumm_dav.c"

echo "== building kernels to .o =="
for f in $SRC; do
    gcc $CFLAGS -c "$f" -o "build/$(basename "${f%.c}").o"
done
echo "  OK ($(echo $SRC | wc -w) modules)"

target="${1:-}"
[ "$target" = "all" ] && target="test diff bench real"

if echo "$target" | grep -q test; then
    echo "== unit tests =="
    gcc $CFLAGS tools/test_native.c $SRC $LDLIBS -o build/test_native.exe
    ./build/test_native.exe
fi

if echo "$target" | grep -q diff; then
    echo "== DIFFERENTIAL kernel tests (kernel vs scalar ref) =="
    gcc $CFLAGS tools/diff_test.c src/wubumm_matmul.c src/wubumm_rmsnorm.c src/wubumm_folded.c src/wubumm_nf4.c $LDLIBS -o build/diff_test.exe
    ./build/diff_test.exe
fi

if echo "$target" | grep -q bench; then
    echo "== benchmark =="
    gcc $CFLAGS tools/bench_native.c $SRC $LDLIBS -o build/bench_native.exe
    ./build/bench_native.exe
fi

if echo "$target" | grep -q real; then
    echo "== real-weight tests =="
    gcc $CFLAGS tools/test_st.c src/wubumm_st.c src/wubumm_nf4.c -lole32 $LDLIBS -o build/test_st.exe
    ./build/test_st.exe
    gcc $CFLAGS tools/test_flow_real.c src/wubumm_flowblock.c src/wubumm_gqa.c src/wubumm_matmul.c src/wubumm_rmsnorm.c src/wubumm_folded.c src/wubumm_nf4.c src/wubumm_st.c $LDLIBS -o build/test_flow_real.exe
    ./build/test_flow_real.exe
    echo "== flowmodel synthetic forward (full 36-block architecture) =="
    gcc $CFLAGS tools/test_flowmodel_link.c src/wubumm_flowmodel.c src/wubumm_fused.c src/wubumm_matmul.c src/wubumm_folded.c src/wubumm_nf4.c src/wubumm_st.c $LDLIBS -o build/test_flowmodel.exe
    ./build/test_flowmodel.exe
    echo "== Music3 E2E denoise loop =="
    gcc $CFLAGS tools/test_music3_e2e.c src/wubumm_sampler.c $LDLIBS -o build/test_music3_e2e.exe
    ./build/test_music3_e2e.exe
fi

if echo "$target" | grep -q test; then
    echo "== fused kernel tests =="
    gcc $CFLAGS tools/test_fused.c src/wubumm_fused.c src/wubumm_matmul.c src/wubumm_folded.c src/wubumm_nf4.c $LDLIBS -o build/test_fused.exe
    ./build/test_fused.exe
    echo "== Snake activation tests =="
    gcc $CFLAGS tools/test_snake.c src/wubumm_snake.c src/wubumm_folded.c $LDLIBS -o build/test_snake.exe
    ./build/test_snake.exe
    echo "== sampler test =="
    gcc $CFLAGS tools/test_sampler.c src/wubumm_sampler.c $LDLIBS -o build/test_sampler.exe
    ./build/test_sampler.exe
    echo "== H3 block test =="
    gcc $CFLAGS tools/test_h3block.c src/wubumm_h3block.c src/wubumm_matmul.c src/wubumm_folded.c src/wubumm_nf4.c src/wubumm_st.c $LDLIBS -o build/test_h3block.exe
    ./build/test_h3block.exe
    echo "== Vulkan context test =="
    gcc $CFLAGS tools/test_vk.c src/wubumm_vk.c -lvulkan-1 $LDLIBS -o build/test_vk.exe
    ./build/test_vk.exe
    echo "== Vulkan GEMM benchmark =="
    gcc $CFLAGS tools/test_vk_gemm.c src/wubumm_vk.c -lvulkan-1 $LDLIBS -o build/test_vk_gemm.exe
    ./build/test_vk_gemm.exe
    echo "== Q2_K native GEMV =="
    gcc $CFLAGS tools/test_q2k.c src/wubumm_q2k.c $LDLIBS -o build/test_q2k.exe
    ./build/test_q2k.exe
    echo "== Q2_K quantized GEMV (stays in quantized space) =="
    gcc $CFLAGS tools/test_q2k_fast.c src/wubumm_q2k_fast.c src/wubumm_q2k.c $LDLIBS -o build/test_q2k_fast.exe
    ./build/test_q2k_fast.exe
    echo "== GGUF reader (H3 model) =="
    gcc $CFLAGS tools/test_gguf.c src/wubumm_gguf.c $LDLIBS -o build/test_gguf.exe
    ./build/test_gguf.exe
    echo "== DAV tokenizer C11 encoder =="
    gcc $CFLAGS tools/test_dav.c src/wubumm_dav.c src/wubumm_snake.c src/wubumm_folded.c $LDLIBS -o build/test_dav.exe
    ./build/test_dav.exe
fi

echo "== done =="
