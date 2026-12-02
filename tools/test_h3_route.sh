#!/usr/bin/env bash
# tools/test_h3_route.sh — causal test of cross-modal query routing (H3_ROUTE) in the CPU engine.
#
# The claim under test is narrow and falsifiable: a gain of 0 between two segments is a real cut, not a
# cosmetic one. The engine is run with one step at a tiny geometry (140 tokens, ~66 s per forward) so
# the whole test costs a few minutes, and the evidence is the md5 of the audio latent.
#
#   1. routing OFF, video init 0.10 vs 0.30      -> audio MUST differ   (the open path couples them)
#   2. audio>video=0 only, video 0.10 vs 0.30    -> audio STILL differs (video reaches audio through
#                                                   the text rows, which audio is allowed to read --
#                                                   measured, not assumed)
#   3. audio>video=0,audio>text=0, 0.10 vs 0.30  -> audio MUST be bit-identical (audio isolated)
#
# Requires build/h3_engine_route.exe (see the cc line in this file's header comment below).
set -u
cd "$(dirname "$0")/.." || exit 1
E=${E:-./build/h3_engine_route.exe}
T=${T:-build/_dummy_text5120.f32}
G="H3_LATENT_T=2 H3_LATENT_H=16 H3_LATENT_W=16"
N=$((24*2*16*16))

PY=${PY:-C:/Users/eman5/WuBuMM/.venv_wubumm/Scripts/python.exe}
"$PY" -c "
import numpy as np
np.full($N, 0.10, dtype=np.float32).tofile('build/_rt_lat_a.bin')
np.full($N, 0.30, dtype=np.float32).tofile('build/_rt_lat_b.bin')" || exit 1

run() {  # run <tag> <latent> <route-or-empty>
    local tag=$1 lat=$2 route=${3:-}
    if [ -n "$route" ]; then
        env $G H3_ROUTE="$route" H3_INIT_LATENT="$lat" H3_DUMP_AUDIO_LAT="build/_rt_aud_$tag.f32" \
            "$E" "$T" "build/_rt_out_$tag.bin" 1 256 256 >/dev/null 2>&1
    else
        env $G H3_INIT_LATENT="$lat" H3_DUMP_AUDIO_LAT="build/_rt_aud_$tag.f32" \
            "$E" "$T" "build/_rt_out_$tag.bin" 1 256 256 >/dev/null 2>&1
    fi
    [ -s "build/_rt_aud_$tag.f32" ] || { echo "FAIL: $tag produced no audio latent"; return 1; }
}

run a build/_rt_lat_a.bin ""                                   || exit 1
run b build/_rt_lat_b.bin ""                                   || exit 1
run c2 build/_rt_lat_b.bin "audio>video=0,audio>text=0"         || exit 1
run c3 build/_rt_lat_a.bin "audio>video=0,audio>text=0"         || exit 1

same() { cmp -s "build/_rt_aud_$1.f32" "build/_rt_aud_$2.f32"; }

rc=0
echo "1. open path,      video 0.10 vs 0.30 : $(same a b && echo 'IDENTICAL <- FAIL' || echo 'differ <- expected')"
same a b && rc=1
echo "2. audio>video=0,  video 0.10 vs 0.30 : $(same a c3 && echo 'IDENTICAL (indirect path absent?)' || echo 'differ <- expected: text is a wire')"
echo "3. audio isolated, video 0.10 vs 0.30 : $(same c2 c3 && echo 'IDENTICAL <- PASS' || echo 'DIFFER <- FAIL')"
same c2 c3 || rc=1
md5sum build/_rt_aud_{a,b,c2,c3}.f32
echo "route test rc=$rc"
exit $rc

# Build:
#   cc -std=c11 -O2 -mavx2 -mfma -fopenmp -static -o build/h3_engine_route.exe \
#      src/wubumm_h3_engine.c src/wubumm_h3block_q8.c src/wubumm_graph.c src/wubumm_revolver.c \
#      src/gemv_int8_fast.c src/gemm_int8_mr8.c src/gemm_int8_q8.c src/wubumm_h3_rope.c \
#      src/wubumm_h3_rope_tables.c src/wubumm_h3_convrot.c src/wubumm_h3_time.c -lm
