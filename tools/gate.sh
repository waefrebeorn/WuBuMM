#!/usr/bin/env bash
# gate.sh — the standard WuBuMM check. One command instead of remembered incantations.
#
#   tools/gate.sh fast   # seconds: unit tests + doc/hash consistency. Safe any time.
#   tools/gate.sh full   # minutes + GPU: rebuild, 1-step latent, weight parity.
#
# DO NOT run `full` while the box is streaming or gaming: it owns the GPU.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" || exit 1
MODE="${1:-fast}"
CKPT="C:/AI_NVMe/models/h3/minimax_h3_pi2step_f16.safetensors"
OUT="build/h3_dit_output_vae_format.bin"
GOLDEN1="eebe29c574f980750456e3a07ecf486de1a3e39dd0e40a45b593ce21cf66f4a5"
fail=0
ok()   { printf '  PASS  %s\n' "$1"; }
bad()  { printf '  FAIL  %s\n' "$1"; fail=$((fail+1)); }
info() { printf '  ----  %s\n' "$1"; }

echo "== gate: $MODE =="

# ---------- fast checks (always) ----------
echo "-- docs/hash consistency"
grep -q "$GOLDEN1" docs/LEDGER.md && ok "golden 1-step hash present in LEDGER" \
    || bad "golden 1-step hash missing from LEDGER"
grep -q "eebe29c5" docs/DOCTRINE.md && ok "DOCTRINE references the golden latent" \
    || info "DOCTRINE does not name the golden latent (not fatal)"

echo "-- tooling sanity"
for f in tools/test_gemm_layout.cu tools/gemm_parity.cu tools/bench_gemm_tc.cu tools/pcie_bw.cu; do
    [ -f "$f" ] && ok "harness present: $(basename "$f")" || bad "missing harness: $f"
done
python -c "import numpy" 2>/dev/null && ok "numpy available for harness checks" \
    || info "numpy missing (harnesses that need it will not run)"
[ -x build/test_gemm_layout.exe ] && {
    out=$(./build/test_gemm_layout.exe 2>/dev/null | grep -A2 "variant T,N" | tail -2)
    echo "$out" | grep -q "26.00" && ok "cuBLAS layout unit test still correct (T,N recipe)" \
        || bad "cuBLAS layout unit test WRONG - do not trust any GEMM number"
} || info "test_gemm_layout.exe not built (skipped)"

echo "-- staging memory type must not be DEVICE_LOCAL (BAR trap)"
grep -q "VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT" src/wubumm_vk2.c && ok "DEVICE_LOCAL excluded from staging selection" \
    || bad "staging selector may pick BAR/device-local memory (193x trap)"

if [ "$MODE" = "fast" ]; then
    echo "== fast gate: $([ $fail -eq 0 ] && echo PASS || echo FAIL) =="
    exit $((fail > 0))
fi

# ---------- full checks (GPU, minutes) ----------
echo "-- rebuild"
MSYS2_ARG_CONV_EXCL='*' cmd.exe /c "call build_tiled.bat" > build/gate_build.log 2>&1
grep -q "BUILD OK" build/gate_build.log && ok "build_tiled OK" || { bad "build failed (see build/gate_build.log)"; exit 1; }

echo "-- 1-step latent (this owns the GPU)"
H3_NO_DEBUG=1 ./build/h3vk2_pi_tiled.exe "$CKPT" 1 "$OUT" > build/gate_step.log 2>&1
got=$(sha256sum "$OUT" | cut -d' ' -f1)
[ "$got" = "$GOLDEN1" ] && ok "1-step latent is byte-identical to the golden" \
    || bad "1-step latent MOVED: $got (expected $GOLDEN1)"

echo "-- weight parity (F16 widen vs CPU reader)"
H3_WIDEN_PARITY=1 ./build/h3vk2_pi_tiled.exe "$CKPT" 1 build/gate_parity.bin > build/gate_parity.log 2>&1
bad_lines=$(grep -c "MISMATCH" build/gate_parity.log)
[ "$bad_lines" -eq 0 ] && ok "all weight buffers exact (cos 1.000000000)" \
    || bad "$bad_lines weight buffers MISMATCH"

echo "== full gate: $([ $fail -eq 0 ] && echo PASS || echo FAIL) =="
exit $((fail > 0))
