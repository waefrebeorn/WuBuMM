#!/bin/bash
# attn_bench.sh -- measure attention kernels under identical conditions, one row per config.
#
# The point is that every claim about attention speed here has to come from a number produced the
# same way, on the same shape, in the same binary. Configurations differ ONLY in which kernel is
# dispatched and at what row-tile size, so the comparison is honest:
#
#   cm2       BR=32 BC=16 f32 K/V   (baseline)
#   cm3       BR=64 BC=16 f32 K/V
#   cm1       BR=64 BC=32 f32 K/V
#   cm2h      BR=32 BC=16 f16 K/V
#   cm3h      BR=64 BC=16 f16 K/V
#
# Reported: median ms/call from the engine's own Vulkan timestamp ledger (H3_VK_TIME=1) plus the
# 'attn call' wall figure, and whether the run completed all 50 blocks. A config that does not
# finish 50/50 blocks is not a result, it is a crash with a number attached.
#
# Usage: bash tools/attn_bench.sh [label:kernel:br:kvhalf ...]
set -u
cd "$(dirname "$0")/.." || exit 1

EXE=build/h3vk2_pi_tiled_vk.exe
M=${H3_MODEL:-C:/HOT/models/h3/minimax_h3_pi2step_1_5_i8_v2.safetensors}
OUT=build/attn_bench.csv
[ -f "$EXE" ] || { echo "missing $EXE - build first" >&2; exit 1; }

# --- pre-flight: this harness is the thing that pollutes the card, so it cleans up after itself ---
# A config that hangs must not outlive the run: an orphaned 8 GB engine costs a whole session of
# false timings (device-local allocs silently fall back to host memory and every number becomes a
# measurement of PCIe). Two engines leaked exactly this way on 2026-12-04 and held 7.0 GiB.
PER_RUN_TIMEOUT=${H3_BENCH_TIMEOUT:-240}
leftovers=$(powershell -NoProfile -Command '(Get-Process -Name h3vk2_pi_tiled_vk -ErrorAction SilentlyContinue | Measure-Object).Count' 2>/dev/null | tr -d ' \r')
if [ "${leftovers:-0}" != "0" ]; then
  echo "!! ${leftovers} engine process(es) already resident - killing before measuring" >&2
  powershell -NoProfile -Command 'Get-Process -Name h3vk2_pi_tiled_vk -ErrorAction SilentlyContinue | Stop-Process -Force' 2>/dev/null
  sleep 3
fi
FREE_MIB=""
# The driver does not return a killed process's VRAM instantly -- a single reading right after
# Stop-Process reads as "card is full" when it is only still being reclaimed, which once refused
# a whole sweep that should have run. Poll for up to 30 s instead of judging on one sample.
for _try in 1 2 3 4 5 6 7 8 9 10; do
  FREE_MIB=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | tr -d ' \r' | head -1)
  if [ -n "${FREE_MIB:-}" ] && [ "$FREE_MIB" -ge 7000 ]; then break; fi
  sleep 3
done
if [ -n "${FREE_MIB:-}" ] && [ "$FREE_MIB" -lt 7000 ]; then
  echo "!! only ${FREE_MIB} MiB free (need >= 7000): results would measure host fallback, not kernels." >&2
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv 2>/dev/null | tr -d '\r' >&2
  echo "   free the card or set H3_BENCH_FORCE=1 to override" >&2
  [ "${H3_BENCH_FORCE:-0}" = "1" ] || exit 2
fi
echo "# pre-flight: free=${FREE_MIB:-?} MiB, engine timeout=${PER_RUN_TIMEOUT}s"

CONFIGS=("$@")
if [ ${#CONFIGS[@]} -eq 0 ]; then
  CONFIGS=(
    "cm2:flash_attn_cm2_shader:32:0"
    "cm3:flash_attn_cm3_shader:64:0"
    "cm1:flash_attn_cm1_shader:64:0"
    "cm2h:flash_attn_cm2h_shader:32:1"
    "cm3h:flash_attn_cm3h_shader:64:1"
  )
fi

[ -f "$OUT" ] || echo "label,kernel,br,kvhalf,blocks,attn_ms_median,attn_ms_wall,done" > "$OUT"

for cfg in "${CONFIGS[@]}"; do
  IFS=: read -r label kern br kv <<<"$cfg"
  log="build/attn_bench_${label}.log"
  echo "--- $label ($kern BR=$br kvhalf=$kv)"
  if [ "$kv" = "1" ]; then
    timeout "$PER_RUN_TIMEOUT" env H3_ATTN_KVHALF=1 H3_ATTN_CMH_NAME="$kern" H3_ATTN_CMH_BR="$br" \
        H3_VK_TIME=1 H3_TIMING=1 H3_SCHED=pi15 "$EXE" "$M" 1 > "$log" 2>&1
  else
    timeout "$PER_RUN_TIMEOUT" env H3_ATTN_CM_NAME="$kern" H3_ATTN_CM_BR="$br" \
        H3_VK_TIME=1 H3_TIMING=1 H3_SCHED=pi15 "$EXE" "$M" 1 > "$log" 2>&1
  fi
  rc=$?
  # 124 = the per-run timeout fired; the engine is a leaked child if anything survived it.
  if [ "$rc" = "124" ]; then
    echo "    TIMEOUT after ${PER_RUN_TIMEOUT}s - killing engine, config recorded as incomplete" >&2
    powershell -NoProfile -Command 'Get-Process -Name h3vk2_pi_tiled_vk -ErrorAction SilentlyContinue | Stop-Process -Force' 2>/dev/null
    sleep 2
  fi
  blocks=$(grep -ac 'TIMING block' "$log")
  # ledger row: "<id> <kernel> <calls> <gpu_ms> <avg_ms> <setup> <gap> <gap_sum> <gap_avg> <pct>" -> avg is NF-5
  med=$(grep -a " $kern " "$log" | tail -1 | awk '{print $(NF-5)}')
  wall=$(grep -a 'attn call' "$log" | tail -1 | sed 's/.*attn call \([0-9.]*\) ms.*/\1/')
  done_ok=0
  [ "$blocks" -eq 50 ] && [ "$rc" -eq 0 ] && done_ok=1
  # replace any prior row for this label so a repeated run cannot leave two versions of the truth
  if [ -f "$OUT" ]; then grep -v "^${label}," "$OUT" > "${OUT}.tmp" && mv "${OUT}.tmp" "$OUT"; fi
  echo "$label,$kern,$br,$kv,$blocks,${med:-NA},${wall:-NA},$done_ok" >> "$OUT"
  printf '    rc=%s blocks=%s median=%s ms  wall=%s ms  complete=%s\n' \
    "$rc" "$blocks" "${med:-NA}" "${wall:-NA}" "$done_ok"
done

echo
echo "=== $OUT ==="
cat "$OUT"
