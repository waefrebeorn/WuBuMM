#!/usr/bin/env bash
# H3 layout gate — the checks that must stay green when the packed layout changes.
#
#   1. build the packer dumper (fails the gate on a compile error)
#   2. layout fixture: constants parsed out of the C, diffed against the golden dump
#   3. AB pack: every row of every geometry bit-exact vs the reference build_packed_sequence
#   4. simple-vs-general packer: the two C packers agree byte-for-byte where both apply (no refs)
#
# Usage: bash tools/h3_gate.sh   (exit 0 == all stages green)
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 2

export PATH="/c/msys64/mingw64/bin:$PATH"
PY="./.venv_wubumm/Scripts/python.exe"
[ -x "$PY" ] || PY="python"
mkdir -p build
FAILED=0

stage() {
    local name="$1"; shift
    echo "----------------------------------------------------------------"
    echo "== $name"
    if "$@"; then
        echo "   $name OK"
    else
        echo "   $name FAIL"
        FAILED=$((FAILED + 1))
    fi
}

build_packer() {
    cc -std=c11 -O2 -Wall -Wextra -o build/h3_pack_dump.exe \
        tools/h3_pack_dump.c src/wubumm_h3_pack.c -lm &&
    cc -std=c11 -O2 -Wall -Wextra -o build/h3_pack_gen_dump.exe \
        tools/h3_pack_gen_dump.c src/wubumm_h3_pack_gen.c src/wubumm_h3_pack.c -lm
}

stage "build packers" build_packer
stage "layout fixture"      "$PY" tools/check_h3_layout_fixture.py
stage "golden packed layout" "$PY" tools/check_h3_packed_golden.py
stage "golden ref layout"   "$PY" tools/check_h3_ref_golden.py
stage "pack AB vs reference" "$PY" tools/ab_h3_pack.py
stage "simple vs gen packer" "$PY" tools/ab_h3_pack_simple_vs_gen.py
stage "rope vs ComfyUI fixture" "$PY" tools/check_h3_rope_fixture.py
stage "rope unit" ./build/test_h3_rope.exe
stage "engine rope wiring" python3 tools/check_h3_engine_rope.py

# ConvRot: the rotation must equal its own matrix (unit) and the exported weights must be closer to
# the fp16 truth once un-rotated (artifact). Both stages are cheap and neither needs the full export.
build_convrot() {
    cc -std=c11 -O2 -Wall -Wextra -Isrc -o build/test_h3_convrot.exe         tools/test_h3_convrot.c src/wubumm_h3_convrot.c -lm
}
stage "convrot unit" build_convrot
stage "convrot unit run" ./build/test_h3_convrot.exe
stage "whole-model parity vs oracle" model_parity
stage "convrot exported weights" "$PY" tools/check_h3_convrot_weights.py

# Whole-model parity against the reference oracle. This is the stage that would have caught the partial
# rotary bug (0.9765) -- the isolated 8-token block gate could not, because it forces RoPE to identity.
# Threshold 0.995 is the current int8 floor (video 0.998680, audio 0.996355), set so a real regression
# trips while the known quantisation gap does not.
model_parity() {
    [ -f build/_ref_h3_video.f32 ] && [ -f build/_ref_h3_audio.f32 ] || {
        echo "   (no oracle dumps: run tools/ref_h3_oracle.py first)"; return 1; }
    H3_PARITY_MIN=0.995 "$PY" tools/cmp_h3_oracle.py
}


# Conditioning stage: the exported condition_proj/token_refiner must be the checkpoint's weights, and
# the engine's forward must agree with a torch run of those same weights. The second stage is the one
# that caught a swapped gate/up and a GQA that the model does not have (cos 0.4467 -> 0.99987).
refiner_build() {
    cc -std=c11 -O2 -mavx2 -mfma -fopenmp -static -o build/test_h3_engine_gate.exe \
        src/wubumm_h3_engine.c src/wubumm_h3block_q8.c src/wubumm_graph.c src/wubumm_revolver.c \
        src/gemv_int8_fast.c src/wubumm_h3_rope.c src/wubumm_h3_rope_tables.c \
        src/wubumm_h3_convrot.c src/wubumm_h3_time.c -lm
}
refiner_forward() {
    refiner_build || return 1
    cc -std=c11 -O2 -Wall -Wextra -o build/h3_make_dummy_text.exe tools/h3_make_dummy_text.c -lm || return 1
    ./build/h3_make_dummy_text.exe build/_gate_text5120.f32 8 5120 11 || return 1
    H3_LATENT_T=13 H3_DUMP_TEXT_ROWS=build/_gate_rows.f32 ./build/test_h3_engine_gate.exe \
        build/_gate_text5120.f32 build/_gate_latent.f32 1 32 32 > build/_gate_rows.log 2>&1 || {
        cat build/_gate_rows.log; return 1; }
    "$PY" tools/check_h3_refiner.py build/_gate_text5120.f32 build/_gate_rows.f32 | tail -3
}
stage "refiner exported weights" "$PY" tools/check_h3_refiner_weights.py
stage "refiner forward vs torch" refiner_forward

# One DiT block, end to end, against a torch run of the same weights. This is the check that found
# the per-channel gate being read as a scalar and the missing learned RMSNorm weights (cos 0.088 ->
# 0.99998). Positions are zero, so RoPE is the identity here and its own stages cover it.
block_forward() {
    cc -std=c11 -O2 -mavx2 -mfma -fopenmp -static -o build/test_h3_block.exe tools/test_h3_block.c \
        src/wubumm_h3block_q8.c src/wubumm_graph.c src/wubumm_revolver.c src/gemv_int8_fast.c \
        src/wubumm_h3_rope.c src/wubumm_h3_rope_tables.c src/wubumm_h3_convrot.c \
        src/wubumm_h3_time.c -lm || return 1
    "$PY" tools/gen_h3_block_golden.py 0 > build/_gate_block_golden.log 2>&1 || {
        tail -5 build/_gate_block_golden.log; return 1; }
    ./build/test_h3_block.exe 0
}
stage "block 0 forward vs torch" block_forward

echo "================================================================"
if [ "$FAILED" -ne 0 ]; then
    echo "H3 GATE: FAIL ($FAILED stage(s))"
    exit 1
fi
echo "H3 GATE: PASS"
exit 0
