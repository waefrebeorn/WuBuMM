#!/usr/bin/env bash
# run_tests.sh - the TAE/decode test suite in one command.
#
# Default is CPU-only so it can run while the GPU is busy streaming.
# Pass --gpu to also run the device tests (short bursts: the conv, ops and chain tests are
# sub-second apart from the CPU reference decode inside the chain test).
#
#   ./tools/run_tests.sh          # CPU only
#   ./tools/run_tests.sh --gpu    # CPU + device
#
# Exit code is non-zero if anything failed, so this works as a pre-commit gate.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 2

GPU=0
[ "${1:-}" = "--gpu" ] && GPU=1

CKPT="build/taeh3_kijai.safetensors"
WRONG_CKPT="C:/AI_NVMe/models/taeh3.safetensors"
pass=0; fail=0; fail_names=()

run() {  # run <name> <bat-or-none> <cmd...>
    local name="$1"; shift
    local bat="$1"; shift
    echo "--- $name"
    if [ "$bat" != "-" ]; then
        if ! MSYS2_ARG_CONV_EXCL='*' cmd.exe /c "call $bat" >/tmp/build_out.txt 2>&1; then
            echo "  BUILD FAILED"; tail -5 /tmp/build_out.txt | sed 's/^/    /'
            fail=$((fail+1)); fail_names+=("$name (build)"); return
        fi
        if ! grep -q "BUILD OK" /tmp/build_out.txt; then
            echo "  BUILD produced no BUILD OK"; tail -5 /tmp/build_out.txt | sed 's/^/    /'
            fail=$((fail+1)); fail_names+=("$name (build)"); return
        fi
    fi
    if "$@" >/tmp/test_out.txt 2>&1; then
        echo "  PASS"; pass=$((pass+1))
    else
        echo "  FAIL"; grep -E "FAIL|error|RESULT" /tmp/test_out.txt | head -5 | sed 's/^/    /'
        fail=$((fail+1)); fail_names+=("$name")
    fi
}

echo "=== TAE / decode test suite ($([ $GPU = 1 ] && echo 'CPU + GPU' || echo 'CPU only')) ==="
echo

# Always: pure CPU units and the decoder self-test against the CPU reference.
run "render + layout known-answer (10 cases)" build_tae_render_test.bat ./build/test_tae_render.exe
run "token-refiner cache strict keys (14 cases)" build_h3_text_cache_test.bat ./build/test_h3_text_cache.exe
run "bf16->f32 exhaustive widening (65536 patterns)" build_bf16_test.bat ./build/test_bf16_convert.exe
run "matmul kernels across shapes (90 combos)" build_h3_linear_test.bat ./build/test_h3_linear.exe

if [ -f "$CKPT" ]; then
    run "TAE C11 decoder self-test" build_tae_test.bat \
        ./build/test_tae.exe "$CKPT" "$WRONG_CKPT"
else
    echo "--- TAE C11 decoder self-test: SKIP (missing $CKPT)"
fi

if [ "$GPU" = 1 ]; then
    run "Vulkan conv kernels vs CPU reference" build_conv_test.bat ./build/test_conv2d_gpu.exe
    run "TAE ops vs CPU formulas" - ./build/test_tae_ops_gpu.exe
    if [ -f "$CKPT" ]; then
        run "GPU chain vs CPU oracle (cos >= 0.999)" build_tae_gpu_test.bat \
            ./build/test_tae_gpu_chain.exe "$CKPT" 8
    fi
fi

echo
echo "=== $pass passed, $fail failed ==="
if [ $fail -gt 0 ]; then
    printf '  failed: %s\n' "${fail_names[@]}"
    exit 1
fi
echo "RESULT: PASS"
