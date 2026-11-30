#!/usr/bin/env bash
# h3_vae_tiled_decode.sh -- decode a full H3 latent by 256px tiles, per the verified recipe.
#
# Recipe (all measured in knowledge/wubumm/vae_tiling_is_mandatory_2026-12-01.md):
#   spatial : 16-token (256px) tiles, 4-token (64px) overlap, keep 32px each side
#   temporal: 7-token chunks, 4-token overlap = 16 frames, keep 8 frames each side
#   per tile: denormalise -> 36 blocks -> pixel finalise -> place at offset
#
# Tiling is legal because the decoder is position-invariant with tile-local rope
# (offset tile verified cos 0.999988; two tiles stitched 0.999964).
set -uo pipefail
LATENT="${1:-build/bench_f16.bin}"
OUTDIR="${2:-build/tiles}"
JOBS="${3:-4}"
VAE="C:/AI_NVMe/models/h3/vae/minimax_h3_video_vae_fp16.safetensors"
PY=/c/AI_NVMe/pi3/venv/Scripts/python.exe
mkdir -p "$OUTDIR"
# GPU-side qkv post-processing: verified cos 0.999992 on the tile, block 0.341 -> 0.309 s, one record batch.
export H3_GPU_QKV="${H3_GPU_QKV:-0}"   # 1 = GPU deinterleave+rope+qk-norm (verified cos 0.999992,
#                                  but slower in the 4-way pool: 3m22s vs 1m19s -- see handoff s.13.

# One tile = ~152 GFLOPS = 0.6% of the card's fp16 peak: it is latency-bound and leaves the GPU idle.
# Several tiles at once costs no extra work and fills that idle time, so the default is parallel.
# Geometry: passed in, then CHECKED against the latent's actual size. This used to be three hardcoded
# lines (T=37; H=28; W=16) which were also swapped -- the real latent is (C=24, T, H=16, W=28), so the 28-token
# axis is WIDTH. A silent mismatch decodes a transposed frame, so a wrong T/H/W is now a hard error.
T="${4:-37}"; H="${5:-16}"; W="${6:-28}"
_tokens=$(( ( $(stat -c%s "$LATENT") / 4 - 2 ) / 24 ))
if [ $(( T * H * W )) -ne "$_tokens" ]; then
  echo "GEOMETRY MISMATCH: T=$T H=$H W=$W -> $(( T * H * W )) tokens, latent has $_tokens." >&2
  echo "Pass the real geometry: $0 <latent> <outdir> <jobs> <T> <H> <W>" >&2
  exit 1
fi
echo "geometry: T=$T H=$H W=$W = $_tokens tokens (checked against the latent)"

TILE=16; TOV=4; TSTEP=$((TILE-TOV))      # 12 tokens step, tiles at 0 and 12
CH=7;  CSTEP=5                           # 7-token chunks with a 5-token step = 7 chunks for T=37;
                                         # this is H3V_TOKENS_CHUNK_SIZE from src/wubumm_vae_temporal.c,
                                         # verified by build/h3_plan_dump.exe 37 -> 7 chunks, 124 frames
# The 28-token WIDTH is the axis that gets tiled (latent is C,T,H=16,W=28); H is only 16 so it never splits.
WOFFS=$(seq 0 $TSTEP $((W-TILE)))
TOFFS=$(seq 0 $CSTEP $((T-CH)))
echo "temporal chunks: $(echo $TOFFS | wc -w)   spatial tiles across W: $(echo $WOFFS | wc -w)   concurrency: $JOBS"

one_tile() {
  local t0=$1 h0=$2 tag="t$1_h$2" t0s=$SECONDS
  [ -f "$OUTDIR/$tag.f32" ] && { echo "skip $tag (done)"; return 0; }
  $PY -c "
import numpy as np,struct
d=open('$LATENT','rb').read(); r,c=struct.unpack('<ii',d[:8])
z=np.frombuffer(d[8:],dtype=np.float32).reshape($T,$H,$W,24)
sub=z[$t0:$t0+$CH, :, $h0:$h0+$TILE, :].reshape(-1,24)   # tile across WIDTH
open('$OUTDIR/$tag.raw','wb').write(struct.pack('<ii',sub.shape[0],24)+sub.tobytes())" || return 1
  # The C11 decoder applies NO latent denormalisation: it consumes the engine latent directly. Running
  # h3_make_take here and feeding it the result applied a second mapping and decoded the wrong magnitude
  # (rms 5.9 instead of 2.56), which is why tiled takes never matched the untitled decode.
  ./build/h3_vae_gpu_v3.exe "$VAE" "$OUTDIR/$tag.raw" "$OUTDIR/$tag.tok" 36 7 16 16 >/dev/null 2>&1 || return 1
  ./build/h3_vae_frames_c11.exe "$OUTDIR/$tag.tok" "$OUTDIR/$tag.f32" 7 16 16 >/dev/null 2>&1 || return 1
  rm -f "$OUTDIR/$tag.raw" "$OUTDIR/$tag.raw_vae_in.bin" "$OUTDIR/$tag.tok"
  echo "done $tag ($((SECONDS-t0s))s)"
}

running=0
for t0 in $TOFFS; do
  for h0 in $WOFFS; do
    one_tile "$t0" "$h0" &
    running=$((running+1))
    if [ "$running" -ge "$JOBS" ]; then wait -n 2>/dev/null || wait; running=$((running-1)); fi
  done
done
wait
# A tile that dies must not be reported as success: count the plan's tags explicitly.
exp=0; missing=""
for t0 in $TOFFS; do
  for h0 in $WOFFS; do
    exp=$((exp+1))
    [ -f "$OUTDIR/t${t0}_h${h0}.f32" ] || missing="$missing t${t0}_h${h0}"
  done
done
got=$(ls "$OUTDIR"/*.f32 2>/dev/null | wc -l)
if [ -n "$missing" ]; then
  echo "FAILED: produced $got of $exp tiles; missing:$missing"
  exit 1
fi
echo "ALL TILES DONE: $got tiles (expected $exp)"
