#!/usr/bin/env bash
# Tight loop: identical seeded 1-block runs must produce byte-identical dumps.
set -e
cd "$(dirname "$0")/.."
export PATH=/c/msys64/mingw64/bin:$PATH
BASE=${H3_BASE:-C:/AI_NVMe/pi3/models/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors}
H3_SEED=42 H3_NBLOCKS=1 ./build/h3vk2_safetensors_v2.exe "$BASE" 1 build/det_a.bin > build/det_a.log 2>&1
H3_SEED=42 H3_NBLOCKS=1 ./build/h3vk2_safetensors_v2.exe "$BASE" 1 build/det_b.bin > build/det_b.log 2>&1
if cmp -s build/det_a.bin build/det_b.bin; then
  echo "H3_DETERMINISM: PASS"
  exit 0
fi
echo "H3_DETERMINISM: FAIL (identical seed produced different dumps)"
exit 1
