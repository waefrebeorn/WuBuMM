#!/usr/bin/env bash
# gate_text_fast.sh — the outstanding precision gate for H3_TEXT_FAST / H3_TEXT_BF16.
#
# Both flags change the token refiner's summation order (8-wide FMA lanes + horizontal add), so
# they are precision changes and cannot be made default on a green build alone. This runs the
# smallest honest test: ONE step, ALL 50 blocks (full model depth, one Euler step) with and without
# the flag, then compares the latents.
#
# It is deliberately expensive (~20 s of full GPU per arm, 2 arms). Because the box streams, the
# script REFUSES to start when the encoder is busy. Override with H3_GATE_FORCE=1 if you know the
# stream is not running.
#
# usage:
#   tools/gate_text_fast.sh              # gate H3_TEXT_BF16 vs naive
#   tools/gate_text_fast.sh --fast       # gate H3_TEXT_FAST (f32 copy) vs naive instead
#
# exit: 0 PASS, 1 FAIL, 2 refused (GPU busy), 3 setup problem
set -u
cd "$(dirname "$0")/.." || exit 3

MODEL="${H3_MODEL:-C:/AI_NVMe/models/h3/minimax_h3_pi2step_f16.safetensors}"
ENGINE="./build/h3vk2_pi_tiled.exe"
A="build/gate_ref.bin"
B="build/gate_flag.bin"

[ -x "$ENGINE" ] || { echo "gate: $ENGINE not built (run build_tiled.bat)" >&2; exit 3; }
[ -f "$MODEL" ] || { echo "gate: model not found: $MODEL" >&2; exit 3; }

# --- refuse to take the GPU while the encoder is working -------------------------------
enc="$(nvidia-smi --query-gpu=utilization.encoder --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')"
enc="${enc:-0}"
if [ "$enc" -gt 10 ] 2>/dev/null; then
    if [ "${H3_GATE_FORCE:-0}" != "1" ]; then
        echo "gate: REFUSING - GPU encoder at ${enc}% (something is streaming)."
        echo "      This gate needs ~20 s of full GPU per arm and would stutter it."
        echo "      Re-run when idle, or set H3_GATE_FORCE=1 to override."
        exit 2
    fi
    echo "gate: encoder at ${enc}%, continuing because H3_GATE_FORCE=1"
fi

FLAG="H3_TEXT_BF16=1"
[ "${1:-}" = "--fast" ] && FLAG="H3_TEXT_FAST=1"
echo "gate: arm A = naive refiner, arm B = $FLAG"
echo "gate: 1 step, all blocks - full model depth"

echo "--- arm A (reference) ---"
env H3_TIMING=1 H3_NO_DEBUG=1 "$ENGINE" "$MODEL" 1 "$A" 2>&1 | grep -E "text conditioning done|diffusion loop|TOTAL" || exit 3

echo "--- arm B ($FLAG) ---"
env H3_TIMING=1 H3_NO_DEBUG=1 $FLAG "$ENGINE" "$MODEL" 1 "$B" 2>&1 | grep -E "text conditioning done|diffusion loop|TOTAL" || exit 3

python - "$A" "$B" <<'PY'
import struct, sys
import numpy as np

def load(p):
    with open(p, 'rb') as f:
        hdr = f.read(8)
    return np.fromfile(p, dtype=np.float32, offset=8), struct.unpack('<2i', hdr)

a, ha = load(sys.argv[1])
b, hb = load(sys.argv[2])
print(f"\ngate: header {ha} vs {hb}, elements {a.size} vs {b.size}")
if a.size != b.size or a.size == 0:
    print("gate: RESULT FAIL - size mismatch or empty output")
    sys.exit(1)
cos = float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b)))
d = np.abs(a - b)
rel = d.max() / np.abs(a).max() if np.abs(a).max() else 0.0
print(f"gate: cosine      = {cos:.12f}")
print(f"gate: max|diff|   = {d.max():.6e}  (relative {rel:.3e})")
print(f"gate: differing   = {int((a != b).sum())}/{a.size}")
ok = cos >= 0.999
print(f"\ngate: RESULT {'PASS' if ok else 'FAIL'} (need cos >= 0.999)")
sys.exit(0 if ok else 1)
PY
