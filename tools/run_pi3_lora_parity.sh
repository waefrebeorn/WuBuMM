#!/usr/bin/env bash
# Run the pi-H3 LoRA applier against a shipped adapter and compare to numpy.
#
#   tools/run_pi3_lora_parity.sh [adapter.safetensors] [case_dir]
#
# The adapter is not in the repo (481 MB), so this is a gate that reports SKIP -- exit 77 -- when the file is absent,
# rather than passing vacuously. Exit codes: 0 pass, 1 fail, 2 setup error, 77 skipped.
set -u
cd "$(dirname "$0")/.." || exit 2

ADAPTER="${1:-${PI3_ADAPTER:-D:/models/h3_adapters/pi_h3_4step_adapter/diffusion_pytorch_model.safetensors}}"
CASES="${2:-build/pi3lora}"
PY="${PY:-./.venv_wubumm/Scripts/python.exe}"
CC_BIN="${CC:-/c/msys64/mingw64/bin/gcc.exe}"

if [ ! -f "$ADAPTER" ]; then
    echo "SKIP: adapter not present ($ADAPTER); set PI3_ADAPTER to run this gate"
    exit 77
fi
[ -x "$PY" ] || { echo "no python with numpy at $PY (set PY=...)" >&2; exit 2; }

mkdir -p "$CASES" || exit 2
"$PY" tools/pi3_lora_ref.py "$ADAPTER" "$CASES" || exit 2

"$CC_BIN" -std=c11 -O2 -mavx2 -mf16c -Isrc \
    src/h3vk2_pi3_parity.c src/h3vk2_pi3.c src/wubumm_safetensors.c -lm \
    -o build/pi3_lora_parity.exe || exit 2

./build/pi3_lora_parity.exe "$ADAPTER" "$CASES"
