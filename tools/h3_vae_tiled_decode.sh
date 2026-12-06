#!/usr/bin/env bash
# h3_vae_tiled_decode.sh -- decode a full H3 latent with the C11 decoder's INTERNAL tiled driver.
#
# The decoder now tiles itself with production reference semantics (ComfyUI tiled_decode +
# decode_temporal; nihui/h3-ncnn-vulkan agree): 256px spatial tiles with 64px-class overlaps
# and per-tile rope ids, temporal clips of 5+2 latents with frame blends. Single-pass global
# decode grids even on known-good latents (roundtrip-verified 2026-12-06), so this script is
# a thin, loud wrapper around one decoder invocation: geometry checked against the latent,
# output frames written directly (finalized [F,3,H,W] f32). H3_VAE_GLOBAL=1 in the environment
# selects the legacy single-pass token output instead (frames file then holds tokens).
#
# Coverage verification used to be per-tile file counting; now the decoder itself refuses
# (frame-count mismatch vs the temporal plan is a hard error inside h3_vae_gpu_v3.c).
set -uo pipefail
LATENT="${1:-build/bench_f16.bin}"
OUTDIR="${2:-build/tiles}"
JOBS="${3:-4}"   # retained for interface compatibility; the internal driver is single-process
VAE="${VAE:-D:/models/h3_refs/MiniMax-H3-video_vae_fp16.safetensors}"
VAE_EXE="${VAE_EXE:-./build/h3_vae_gpu.exe}"
mkdir -p "$OUTDIR"
for f in "$LATENT" "$VAE" "$VAE_EXE"; do
  if [ ! -f "$f" ]; then echo "MISSING: $f" >&2; exit 1; fi
done

# Geometry: passed in, then CHECKED against the latent's actual size. A silent mismatch decodes a transposed frame, so a wrong T/H/W is a hard error here and in the decoder.
T="${4:-37}"; H="${5:-16}"; W="${6:-28}"
_tokens=$(( ( $(stat -c%s "$LATENT") / 4 - 2 ) / 24 ))
if [ $(( T * H * W )) -ne "$_tokens" ]; then
  echo "GEOMETRY MISMATCH: T=$T H=$H W=$W -> $(( T * H * W )) tokens, latent has $_tokens." >&2
  echo "Pass the real geometry: $0 <latent> <outdir> <jobs> <T> <H> <W>" >&2
  exit 1
fi
echo "geometry: T=$T H=$H W=$W = $_tokens tokens (checked against the latent)"

OUT="$OUTDIR/frames.f32"
echo "decoding (internal tiled driver) -> $OUT"
"$VAE_EXE" "$VAE" "$LATENT" "$OUT" 36 "$T" "$H" "$W" || { echo "FAILED: decoder exited nonzero" >&2; exit 1; }
if [ ! -s "$OUT" ]; then echo "FAILED: no output frames written" >&2; exit 1; fi
echo "DONE: $OUT ($(stat -c%s "$OUT") bytes)"

