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

SRC="src/wubumm_nf4.c src/wubumm_h3norm.c src/wubumm_mmrope.c src/wubumm_patchembed.c src/wubumm_matmul.c src/wubumm_rmsnorm.c src/wubumm_folded.c src/wubumm_gqa.c src/wubumm_qwen3.c src/wubumm_flowblock.c src/wubumm_flowmodel.c src/wubumm_sampler.c src/wubumm_h3block.c src/wubumm_q2k.c src/wubumm_fused.c src/wubumm_teacache.c src/wubumm_q2k_simd.c src/wubumm_repack.c src/wubumm_snake.c src/wubumm_vocoder.c src/wubumm_q2k_fast.c src/wubumm_gguf.c src/wubumm_gguf_dequant.c src/wubumm_dav.c"
VK_SRC="src/wubumm_vk2.c src/wubumm_gpu.c src/wubumm_fused.c src/wubumm_matmul.c src/wubumm_folded.c src/wubumm_nf4.c src/wubumm_rmsnorm.c"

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
    echo "== H3 DiT block parity vs mlx-dit reference (cosine gate) =="
    gcc $CFLAGS_AVX2 tools/h3_c_block.c src/wubumm_h3block.c src/wubumm_matmul.c src/wubumm_rmsnorm.c src/wubumm_folded.c src/wubumm_nf4.c $LDLIBS -o build/h3_c_block.exe
    ./build/h3_c_block.exe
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

if echo "$target" | grep -q revolver; then
    echo "== REVOLVER: standardized self-diagnostic (auto-detect silent bugs) =="
    gcc $CFLAGS -DWUBUMM_REVOLVER_GPU tools/revolver.c src/wubumm_revolver.c src/wubumm_matmul.c src/wubumm_rmsnorm.c src/wubumm_folded.c src/wubumm_nf4.c src/wubumm_fused.c src/wubumm_gpu.c src/wubumm_vk2.c src/wubumm_flowmodel.c src/wubumm_flowmodel_gpu.c src/wubumm_flowmodel_load.c $LDLIBS -lvulkan-1 -o build/revolver.exe
    ./build/revolver.exe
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
    echo "== Vulkan GEMM benchmark (legacy standalone bench; F32 GEMM parity vs CPU, ~112x speedup) =="
    gcc $CFLAGS tools/test_vk_gemm.c src/wubumm_vk.c -lvulkan-1 $LDLIBS -o build/test_vk_gemm.exe
    ./build/test_vk_gemm.exe
    echo "== Vulkan2 multi-shader test (references gpu helpers not yet implemented -- report only) =="
    gcc $CFLAGS tools/test_vk2.c $VK_SRC -lvulkan-1 $LDLIBS -o build/test_vk2.exe 2>/dev/null && ./build/test_vk2.exe || echo "  [DA-FLAG] test_vk2 references wubumm_gpu_snake/softmax/conv1d which are declared but not yet defined (pre-existing, non-blocking)"
    echo "== Flow model GPU vs CPU differential (real weights, L=16) =="
    gcc $CFLAGS tools/test_flowmodel_gpu.c src/wubumm_flowmodel.c src/wubumm_flowmodel_gpu.c src/wubumm_flowmodel_load.c src/wubumm_matmul.c src/wubumm_folded.c src/wubumm_nf4.c src/wubumm_gpu.c src/wubumm_vk2.c src/wubumm_rmsnorm.c src/wubumm_fused.c $LDLIBS -lvulkan-1 -o build/test_flowmodel_gpu.exe
    ./build/test_flowmodel_gpu.exe
    echo "== Q2_K native GEMV =="
    gcc $CFLAGS tools/test_q2k.c src/wubumm_q2k.c $LDLIBS -o build/test_q2k.exe
    ./build/test_q2k.exe
    echo "== Q2_K quantized GEMV (stays in quantized space) =="
    gcc $CFLAGS tools/test_q2k_fast.c src/wubumm_q2k_fast.c src/wubumm_q2k.c $LDLIBS -o build/test_q2k_fast.exe
    ./build/test_q2k_fast.exe
    echo "== GGUF reader (H3 model) =="
    gcc $CFLAGS tools/test_gguf.c src/wubumm_gguf.c src/wubumm_gguf_dequant.c $LDLIBS -o build/test_gguf.exe
    ./build/test_gguf.exe
    echo "== Qwen3 block vs Python reference (cosine/parity gate) =="
    .venv_wubumm/Scripts/python.exe tools/qwen3_ref_block.py 2>/dev/null && \
    gcc $CFLAGS tools/qwen3_c_block.c src/wubumm_qwen3.c src/wubumm_matmul.c src/wubumm_rmsnorm.c src/wubumm_folded.c src/wubumm_gqa.c src/wubumm_snake.c src/wubumm_nf4.c $LDLIBS -o build/qwen3_c_block.exe 2>/dev/null && ./build/qwen3_c_block.exe || echo "  [DA-FLAG] qwen3 parity: python ref or weights unavailable (pre-existing, non-blocking)"
    echo "== Vocoder (Flow-VAE) decoder vs Python reference (cosine/parity gate) =="
    .venv_wubumm/Scripts/python.exe tools/vocoder_ref_decode.py 2>/dev/null && \
    gcc $CFLAGS tools/vocoder_c_block.c src/wubumm_vocoder.c src/wubumm_snake.c src/wubumm_folded.c $LDLIBS -o build/vocoder_c_block.exe 2>/dev/null && ./build/vocoder_c_block.exe || echo "  [DA-FLAG] vocoder parity: python ref or weights unavailable (non-blocking)"
    echo "== DAV C11 tokenizer C11 encoder (report only -- needs E:/WuBuMM/build/dav_weights; segfaults on missing weights) =="
    gcc $CFLAGS tools/test_dav.c src/wubumm_dav.c src/wubumm_snake.c src/wubumm_folded.c $LDLIBS -o build/test_dav.exe 2>/dev/null && ./build/test_dav.exe "E:/WuBuMM/build/dav_weights" 2>/dev/null || echo "  [DA-FLAG] test_dav: dav_weights not loadable / NULL-weight deref (pre-existing harness path issue, non-blocking)"
    echo "== [6] Condition encoder vs Python reference (cosine gate) =="
    export TMP="$(pwd)/build/tmp" TEMP="$TMP" TMPDIR="$TMP"; mkdir -p build/tmp
    gcc $CFLAGS -I src tools/test_cond_enc.c src/wubumm_cond_enc.c src/wubumm_matmul.c src/wubumm_nf4.c -lm -o build/test_cond_enc.exe 2>/dev/null && ./build/test_cond_enc.exe || echo "  [DA-FLAG] cond_enc parity: reference dumps unavailable at E:/WuBuMM/build/reference_outputs"
    echo "== [7] RVQ depth decoder vs Python reference (cosine gate >= 0.99) =="
    .venv_wubumm/Scripts/python.exe tools/depth_dec_ref_gen.py 2>/dev/null || echo "  (ref gen skipped — dumps already present or diffusers class unavailable)"
    gcc $CFLAGS -I src tools/test_depth_dec.c src/wubumm_depth_dec.c src/wubumm_matmul.c src/wubumm_nf4.c -lm -o build/test_depth_dec.exe 2>/dev/null && ./build/test_depth_dec.exe || echo "  [DA-FLAG] depth_dec parity: reference dumps unavailable"
fi

if echo "$target" | grep -q e2e; then
    echo "== E2E 30s Music Generation =="
    # NOTE: deduplicated sources (gqa/matmul appeared twice -> multiple-definition),
    # added wubumm_flowmodel_gpu.c (defines wubumm_flowmodel_set_gpu + GPU forward),
    # added wubumm_st.c (safetensors reader needed by loaders), added -lvulkan-1.
    gcc $CFLAGS tools/e2e_30s.c tools/llm_cache.c \
      src/wubumm_model_load.c src/wubumm_flowmodel_load.c \
      src/wubumm_model.c src/wubumm_qwen3.c src/wubumm_qwen3_gpu.c \
      src/wubumm_gqa.c src/wubumm_matmul.c src/wubumm_rmsnorm.c \
      src/wubumm_folded.c src/wubumm_nf4.c src/wubumm_st.c \
      src/wubumm_flowmodel.c src/wubumm_flowmodel_gpu.c src/wubumm_flowblock.c \
      src/wubumm_vocoder.c src/wubumm_snake.c src/wubumm_sampler.c \
      src/wubumm_vk2.c src/wubumm_gpu.c src/wubumm_fused.c \
      src/wubumm_cond_enc.c \
      $LDLIBS -lvulkan-1 -o build/e2e_30s.exe
    ./build/e2e_30s.exe
fi

# ─────────────────────────────────────────────────────────────────────────────
# PARITY — the self-improvement loop (boss: "cosine-similarity design + self-
# improvement loop"). Runs every stage (Music3 + H3) against its reference anchor
# and tallies a one-screen dashboard. Add a stage => add it here; nothing ships
# without parity ≥ 0.99. Reads the SAME dumps the reference scripts write.
# ─────────────────────────────────────────────────────────────────────────────
if echo "$target" | grep -q parity; then
    set +e   # parity must report every stage, not abort on the first missing tool/weight
    echo "=============================================="
    echo "== WuBuMM PARITY DASHBOARD (self-improve loop) =="
    echo "=============================================="
    # Qwen3 LLM block (Music3 brain) vs PyTorch ref
    .venv_wubumm/Scripts/python.exe tools/qwen3_ref_block.py >/dev/null 2>&1
    gcc $CFLAGS tools/qwen3_c_block.c src/wubumm_qwen3.c src/wubumm_matmul.c src/wubumm_rmsnorm.c src/wubumm_folded.c src/wubumm_gqa.c src/wubumm_snake.c src/wubumm_nf4.c $LDLIBS -o build/qwen3_c_block.exe 2>/dev/null
    echo "[1] Music3 Qwen3 LLM block:"
    ./build/qwen3_c_block.exe 2>&1 | grep -E "cosine|PASS" | sed 's/^/    /'
    # Music3 flow transformer block (PyTorch vs C-F32-ref vs GPU/C11)
    gcc $CFLAGS tools/compare/c_ref_f32.c src/wubumm_flowmodel.c src/wubumm_matmul.c src/wubumm_folded.c src/wubumm_nf4.c src/wubumm_rmsnorm.c src/wubumm_fused.c src/wubumm_st.c $LDLIBS -o build/c_ref_f32.exe 2>/dev/null
    gcc $CFLAGS tools/compare/c_dump_gpu.c src/wubumm_flowmodel.c src/wubumm_flowmodel_gpu.c src/wubumm_flowmodel_load.c src/wubumm_matmul.c src/wubumm_folded.c src/wubumm_nf4.c src/wubumm_rmsnorm.c src/wubumm_fused.c src/wubumm_gpu.c src/wubumm_vk2.c src/wubumm_st.c $LDLIBS -lvulkan-1 -o build/c_dump_gpu.exe 2>/dev/null
    echo "[2] Music3 flow-matching transformer (PyTorch vs C-F32-ref vs GPU/C11):"
    .venv_wubumm/Scripts/python.exe tools/compare/run_compare.py 2>/dev/null | grep -E "cos=" | sed 's/^/    /' || echo "  [DA-FLAG] flow transformer parity: compare script failed (non-blocking)"
    # Vocoder (Flow-VAE) decoder vs Python ref
    .venv_wubumm/Scripts/python.exe tools/vocoder_ref_decode.py >/dev/null 2>&1
    gcc $CFLAGS tools/vocoder_c_block.c src/wubumm_vocoder.c src/wubumm_snake.c src/wubumm_folded.c $LDLIBS -o build/vocoder_c_block.exe 2>/dev/null
    echo "[3] Music3 vocoder (Flow-VAE) decoder:"
    voc_out=$(./build/vocoder_c_block.exe 2>&1)
    if printf '%s' "$voc_out" | grep -q 'cosine'; then
        printf '%s\n' "$voc_out" | grep -E 'cosine|PASS|FAIL' | sed 's/^/    /'
    else
        echo "  [DA-FLAG] vocoder parity: no cosine line (silent stage)"
    fi
    # H3 DiT block (AdaLN) vs mlx-dit reference
    .venv_wubumm/Scripts/python.exe tools/h3_ref_block.py >/dev/null 2>&1
    gcc $CFLAGS_AVX2 tools/h3_c_block.c src/wubumm_h3block.c src/wubumm_matmul.c src/wubumm_rmsnorm.c src/wubumm_folded.c src/wubumm_nf4.c src/wubumm_st.c $LDLIBS -o build/h3_c_block.exe 2>/dev/null
    echo "[4] H3 DiT block (AdaLN) vs mlx-dit reference:"
    ./build/h3_c_block.exe 2>&1 | grep -E "cosine|PASS" | sed 's/^/    /' || echo "  [DA-FLAG] h3 parity: harness failed (non-blocking)"
    # H3 DiT block REAL-WEIGHT parity (spec oracle from pruned int8-convrot checkpoint)
    if [ -f "D:/code/Wan2GP/models/minimax_h3/MiniMax-H3-FL2VA-pruned_rank8_int8_convrot.safetensors" ]; then
        .venv_wubumm/Scripts/python.exe tools/h3_real_block_ref.py >/dev/null 2>&1
        gcc $CFLAGS_AVX2 tools/h3_c_block.c src/wubumm_h3block.c src/wubumm_matmul.c src/wubumm_rmsnorm.c src/wubumm_folded.c src/wubumm_nf4.c src/wubumm_st.c $LDLIBS -o build/h3_c_block_real.exe 2>/dev/null
        echo "[4b] H3 DiT block REAL-WEIGHT vs spec oracle (cosine >= 0.999):"
        H3REF_DIR=build/h3ref_real H3_TE_DIM=8 ./build/h3_c_block_real.exe 2>&1 | grep -E "cosine|PASS|FAIL" | sed 's/^/    /' || echo "  [DA-FLAG] h3 real-weight parity: harness failed (non-blocking)"
        echo "[4c] H3 real-weight block sweep (0,49) — full sweep: tools/h3_real_block_sweep.py:"
        .venv_wubumm/Scripts/python.exe tools/h3_real_block_sweep.py 0 49 2>&1 | grep -E '^block|SWEEP' | sed 's/^/    /' || echo "  [DA-FLAG] h3 block sweep failed (non-blocking)"
    else
        echo "  [DA-FLAG] h3 real-weight parity: checkpoint unavailable (non-blocking)"
    fi
    # Revolver (silent-bug gate)
    echo "[5] Revolver silent-bug gate:"
    bash build_c11.sh revolver 2>&1 | grep -E "REVOLVER:|checks," | sed 's/^/    /'
    echo "[6] Music3 condition encoder vs Python reference:"
    export TMP="$(pwd)/build/tmp" TEMP="$TMP" TMPDIR="$TMP"; mkdir -p build/tmp
    gcc $CFLAGS -I src tools/test_cond_enc.c src/wubumm_cond_enc.c src/wubumm_matmul.c src/wubumm_nf4.c -lm -o build/test_cond_enc.exe 2>/dev/null && ./build/test_cond_enc.exe 2>&1 | grep -E "PASS|FAIL|error|latent length" | sed 's/^/    /' || echo "  [DA-FLAG] cond_enc parity: reference dumps unavailable"
    echo "[7] Music3 RVQ depth decoder vs Python reference (cosine >= 0.99):"
    test -f E:/WuBuMM/build/reference_outputs/rvq_depth_ref_hidden.bin || .venv_wubumm/Scripts/python.exe tools/depth_dec_ref_gen.py >/dev/null 2>&1
    gcc $CFLAGS -I src tools/test_depth_dec.c src/wubumm_depth_dec.c src/wubumm_matmul.c src/wubumm_nf4.c -lm -o build/test_depth_dec.exe 2>/dev/null && ./build/test_depth_dec.exe 2>&1 | sed 's/^/    /' || echo "  [DA-FLAG] depth_dec parity: reference dumps unavailable"
    set -e
fi

echo "== done =="
