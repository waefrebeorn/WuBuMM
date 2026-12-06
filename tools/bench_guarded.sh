#!/usr/bin/env bash
# Guarded benchmark runner.
#
# Two contamination modes burned real measurements on this project:
#   1. A second engine alive on the same GPU. Two 7.5 GB workloads on an 8 GB card
#      report ~3.4x the per-block time of a solitary run. Task Manager showed it.
#   2. H3_* variables leaking from an earlier sweep in the same shell
#      (H3_GEMM_I8RAW=2 alone changes steady state from ~1.1 s to ~3.8 s/block).
#      The terminal session persists exports, so "baseline" silently became i8raw.
#
# Both are silent. This script makes them loud and refuses to run.
#
# Usage:  bash tools/bench_guarded.sh <label> [ENV=VAL ...] -- <engine args>
#   e.g.  bash tools/bench_guarded.sh cm3 H3_ATTN_CM_NAME=flash_attn_cm3_shader H3_ATTN_CM_BR=64 -- 1
set -u
ROOT="${ROOT:-/d/WuBu/WuBuMM}"
MODEL="${MODEL:-C:/HOT/models/h3/minimax_h3_pi2step_1_5_i8_v2.safetensors}"
LABEL="${1:?label required}"; shift

cd "$ROOT" || exit 1

# --- split ENV=VAL pairs from engine args at the '--' separator -----------------
PAIRS=(); ARGS=(); seen_sep=0
for a in "$@"; do
    if [ "$a" = "--" ]; then seen_sep=1; continue; fi
    if [ $seen_sep -eq 0 ]; then PAIRS+=("$a"); else ARGS+=("$a"); fi
done

# --- gate 1: no other engine may be alive ---------------------------------------
count_engines() {
    powershell -NoProfile -Command \
      '(Get-Process | Where-Object {$_.ProcessName -like "*h3vk2*"} | Measure-Object).Count' \
      2>/dev/null | tr -d '\r\n '
}
N=$(count_engines)
if [ "${N:-0}" != "0" ]; then
    echo "REFUSING: $N engine process(es) already running." >&2
    echo "  Two engines on one card is the contamination that faked 3.9 s/block." >&2
    echo "  Kill them first:  powershell -c 'Get-Process *h3vk2* | Stop-Process -Force'" >&2
    exit 2
fi

# --- gate 2: scrub the environment ----------------------------------------------
for v in $(env | grep -oE '^H3_[A-Z0-9_]+'); do unset "$v"; done

FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | tr -d '\r ')
if [ "${FREE:-0}" -lt 7000 ]; then
    echo "WARNING: only ${FREE} MiB free before start; expect alloc fallbacks." >&2
fi

# --- run -------------------------------------------------------------------------
echo "=== $LABEL | free=${FREE}MiB | engines=0 | H3_* scrubbed ==="
echo "    overrides: ${PAIRS[*]:-none}"
LOG="build/guard_${LABEL}.log"
env ${PAIRS[@]+"${PAIRS[@]}"} H3_TIMING=1 H3_SCHED=pi15 \
    ./build/h3vk2_pi_tiled_vk.exe "$MODEL" ${ARGS[@]+"${ARGS[@]}"} > "$LOG" 2>&1
RC=$?

# --- report ----------------------------------------------------------------------
BLOCKS=$(grep -ac 'TIMING block' "$LOG")
STEADY=$(grep -aoE 'compute=[0-9.]+ms' "$LOG" \
         | sed 's/compute=\([0-9.]*\)ms/\1/' \
         | awk '$1<5000{n++;s+=$1} END{printf "%d",(n?s/n:0)}')
TOTAL=$(grep -a '^ *TOTAL ' "$LOG" | tail -1 | awk '{print $2}')
SAVED=$(grep -ac 'Saved:' "$LOG")
FALLB=$(grep -ac 'DEVICE_LOCAL alloc FAILED' "$LOG")
printf "  %-10s rc=%s blocks=%s steady=%sms TOTAL=%ss saved=%s fallbacks=%s\n" \
       "$LABEL" "$RC" "$BLOCKS" "${STEADY:-NA}" "${TOTAL:-NA}" "$SAVED" "$FALLB"
echo "  log: $LOG"
[ "$BLOCKS" -ge 50 ] || echo "  WARNING: incomplete run ($BLOCKS/50 blocks) - do not treat as a result." >&2
