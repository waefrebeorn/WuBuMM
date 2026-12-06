#!/bin/bash
# rebuild_shader_headers.sh — compile every shaders/*.comp and re-emit its src/vulkan/*_shader.h.
#
# The engine links the header, not the .comp, so this is the only thing that makes a shader edit
# real. tools/check_shaders.py (run by build_tiled.sh) fails the build when they disagree; this
# script is the fix it points at.
#
# One canonical toolchain, on purpose: this tree's headers were once generated at four different
# times with --target-env vulkan1.1 / 1.3 / 1.5 / 1.6, so they differed in SPIR-V version and
# generator words and could not be compared to each other. Everything goes through the same glslc
# and the same env here, which makes byte comparison meaningful.
#
# Usage:
#   bash tools/rebuild_shader_headers.sh              # rebuild all
#   bash tools/rebuild_shader_headers.sh cm1 qknorm   # only shaders whose name contains a substring
#   H3_SPV_TARGET_ENV=vulkan1.3 bash tools/...        # override (must match check_shaders.py)
#
# A shader only gets a header if src/vulkan/<stem>_shader.h already exists -- this regenerates,
# it does not invent registrations. The .spv stem must equal the header stem because spv2h derives
# the C symbol name from the filename (build/cm2_vulkan1.spv -> cm2_vulkan1_shader, which silently
# fails to satisfy a registration looking for flash_attn_cm2_shader).
set -u
cd "$(dirname "$0")/.." || exit 1

GLSLC="${GLSLC:-C:/VulkanSDK/1.4.357.0/Bin/glslc.exe}"
TARGET_ENV="${H3_SPV_TARGET_ENV:-vulkan1.1}"
SPV2H="${SPV2H:-build/spv2h.exe}"

if [ ! -x "$SPV2H" ]; then
  echo "rebuild_shader_headers: $SPV2H missing." >&2
  echo "  build it with: cl /nologo /O2 /std:c11 /W0 /Fe:build/spv2h.exe tools/spv2h.c" >&2
  exit 2
fi
if [ ! -x "$GLSLC" ] && [ ! -f "$GLSLC" ]; then
  echo "rebuild_shader_headers: glslc not found at $GLSLC (set GLSLC=...)" >&2
  exit 2
fi

mkdir -p build
filters=("$@")
reb=0; skip=0; fail=0
for comp in shaders/*.comp; do
  [ -e "$comp" ] || continue
  stem="$(basename "$comp" .comp)"
  if [ ${#filters[@]} -gt 0 ]; then
    hit=0
    for f in "${filters[@]}"; do case "$stem" in *"$f"*) hit=1;; esac; done
    [ "$hit" = 1 ] || continue
  fi
  hdr="src/vulkan/${stem}_shader.h"
  if [ ! -f "$hdr" ]; then
    echo "  skip  $stem (no $hdr)"
    skip=$((skip+1)); continue
  fi
  spv="build/${stem}.spv"
  if ! "$GLSLC" --target-env="$TARGET_ENV" -fshader-stage=compute "$comp" -o "$spv" 2>"build/${stem}.glslc.err"; then
    echo "  FAIL  $stem (compile): $(head -1 "build/${stem}.glslc.err")"
    fail=$((fail+1)); continue
  fi
  before=$(stat -c%s "$hdr")
  if ! "$SPV2H" "$spv" "$hdr" >/dev/null 2>&1; then
    echo "  FAIL  $stem (spv2h)"
    fail=$((fail+1)); continue
  fi
  after=$(stat -c%s "$hdr")
  echo "  ok    $stem  header ${before} -> ${after} B  ($(stat -c%s "$spv") B spv)"
  reb=$((reb+1))
done
echo "rebuild_shader_headers: $reb rebuilt, $skip skipped, $fail failed (target-env=$TARGET_ENV)"
[ "$fail" -eq 0 ] || exit 1
