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
stage "convrot exported weights" "$PY" tools/check_h3_convrot_weights.py

echo "================================================================"
if [ "$FAILED" -ne 0 ]; then
    echo "H3 GATE: FAIL ($FAILED stage(s))"
    exit 1
fi
echo "H3 GATE: PASS"
exit 0
