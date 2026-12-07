#!/bin/bash
# render_take_gpu.sh — GPU-only H3 take chain (no CPU engine anywhere):
#   Qwen3-VL-32B text encoder (GPU, C11/Vulkan) -> Vulkan DiT (2-step pi) -> tiled GPU VAE -> MP4
#
# Usage: bash scripts/render_take_gpu.sh "<prompt>" <outdir> [W] [H] [T]
#   defaults: W=1248 H=704 T=7 (720p). T must satisfy the H3 temporal lattice (T = 5k+2);
#   W,H must be multiples of 32 (latent patch grid is 2x2). Invalid geometry fails loudly.
#
# Every width/height/count below is DERIVED (from the prompt, the tap header, the file sizes,
# the VAE log) — nothing about a specific checkpoint or geometry is compiled in here.
# The DiT bakes latent geometry at build time (build_vk.sh -D), so exes are cached per
# geometry under build/h3vk2_pi_tiled_t<T>_h<LH>_w<LW>.exe and built on first use.
#
# Env overrides: H3_TEXTENC_CKPT, H3_DIT_CKPT, H3_VAE_CKPT, H3_TEXT_SCALE (default 1),
#                H3_TOKENIZER_JSON (default D:/models/qwen3vl_4b/tokenizer.json)
set -eu
cd "$(dirname "$0")/.."

PROMPT="${1:?prompt required}"
OUTDIR="${2:?outdir required}"
W="${3:-1248}"; H="${4:-704}"; T="${5:-7}"

if [ $((T % 5)) -ne 2 ]; then echo "[take-gpu] FAIL: LATENT_T=$T not in 5k+2 lattice (2,7,12,...)" >&2; exit 2; fi
if [ $((W % 32)) -ne 0 ] || [ $((H % 32)) -ne 0 ]; then echo "[take-gpu] FAIL: W/H must be multiples of 32 (got ${W}x${H})" >&2; exit 2; fi
LW=$((W / 16)); LH=$((H / 16))

TEXTENC_CKPT="${H3_TEXTENC_CKPT:-D:/code/Wan2GP/ckpts/Qwen3-VL-32B-Instruct/Qwen3-VL-32B-Instruct-layer50_quanto_bf16_int8.safetensors}"
MANIFEST32="build/qwen3vl32.manifest.json"
DIT_CKPT="${H3_DIT_CKPT:-D:/models/h3_ref/minimax_h3_pi2step_f16_ref.safetensors}"
VAE_CKPT="${H3_VAE_CKPT:-D:/models/h3_refs/MiniMax-H3-video_vae_fp16.safetensors}"
export QWEN_TAP=50   # 32B checkpoint is truncated at layer 50; tap = last hidden, unnormalized

for f in "$TEXTENC_CKPT" "$MANIFEST32" "$DIT_CKPT" "$VAE_CKPT"; do
  [ -f "$f" ] || { echo "[take-gpu] FAIL: missing $f" >&2; exit 2; }
done

mkdir -p "$OUTDIR" build/embed_cache
export PATH="/c/msys64/mingw64/bin:$PATH"

# Cold page-cache streaming of multi-GB checkpoints costs minutes of fault time per run
# (measured: 333-906s cold vs 81s warm). A sequential warmup read costs ~9s at 4.4GB/s
# and collapses the cold case to the warm case. Always worth it for >1GB inputs.
warmup() { dd if="$1" of=/dev/null bs=4M status=none 2>/dev/null || true; }
warmup "$TEXTENC_CKPT"

# ---- 1. text encode (cached by prompt hash; header stripped to DiT raw format) ----
HASH=$(printf '%s|%s' "$PROMPT" "$(md5sum build/h3_textenc_gpu.exe 2>/dev/null | cut -c1-12)" | sha256sum | cut -c1-16)
RAW="build/embed_cache/${HASH}_x${H3_TEXT_SCALE:-1}.rawbin"
if [ ! -f "$RAW" ]; then
  echo "[take-gpu] 1/4 text encode (32B, tap 50) prompt=$HASH"
  rm -f build/qwen3vl_4b_embeds_tap.f32   # never let a stale tap through (loud at the cp)
  ./build/h3_textenc_gpu.exe "$MANIFEST32" "$TEXTENC_CKPT" "$PROMPT" > "$OUTDIR/encode.log" 2>&1
  dd if=build/qwen3vl_4b_embeds_tap.f32 of=build/text_embeds_raw.bin bs=4 skip=2 2>/dev/null
  if [ "${H3_TEXT_SCALE:-1}" != "1" ]; then
    ./build/scale_f32.exe build/text_embeds_raw.bin "$RAW" "${H3_TEXT_SCALE}"
  else
    cp build/text_embeds_raw.bin "$RAW"
  fi
else
  echo "[take-gpu] 1/4 text encode CACHED ($HASH)"
  cp "$RAW" build/text_embeds_raw.bin
fi
rm -f build/text_embeds_raw_meta.txt   # DiT derives token count from file size; no stale meta

# ---- 2. DiT (per-geometry exe, built on first use) ----
DIT_EXE="build/h3vk2_pi_tiled_vk.exe"
export H3_LATENT_T="$T" H3_LATENT_H="$LH" H3_LATENT_W="$LW"   # runtime geometry (one exe, all shapes)
if [ ! -f "$DIT_EXE" ]; then
  echo "[take-gpu] building DiT for geometry T=$T ${LH}x${LW} (one-time)"
  bash build_vk.sh "$T" "$LH" "$LW" "_vk" > "$OUTDIR/dit_build.log" 2>&1
fi
echo "[take-gpu] 2/4 DiT 2-step pi (geometry ${T}x${LH}x${LW})"
warmup "$DIT_CKPT"
cat build/tmp/i4_*.bin > /dev/null 2>&1 || true   # warm the i4 pack cache too when present
export H3_WS_MIN_MB="${H3_WS_MIN_MB:-45000}"  # pin working set against balance-set trim (8192 was not enough: measured 1183s thrash vs 82s at 45000; H3_STAGE_MT removed: measured velocity corruption)
export H3_I4_CACHE="${H3_I4_CACHE:-1}"        # i4 pack cache: first run packs, later runs stream ~17GB not 40GB (H3_DIT_I4=0 -> fp16 path)
if [ "${H3_DIT_I4:-1}" = "0" ]; then export H3_I4_CACHE=0; fi
S=$(date +%s)
timeout 1800 "$DIT_EXE" "$DIT_CKPT" 2 "$OUTDIR/latent.bin" > "$OUTDIR/dit.log" 2>&1
echo "[take-gpu] DiT done in $(( $(date +%s) - S ))s"
grep -E "Sigmas:|text_len=" "$OUTDIR/dit.log" | sed 's/^/[take-gpu]   /' || true

# ---- 3. VAE decode (tiled default; frame count parsed from its own log) ----
echo "[take-gpu] 3/4 VAE tiled decode"
timeout 900 ./build/h3_vae_gpu.exe "$VAE_CKPT" "$OUTDIR/latent.bin" "$OUTDIR/frames.f32" 36 "$T" "$LH" "$LW" > "$OUTDIR/vae.log" 2>&1
NFRAMES=$(grep 'Done (tiled' "$OUTDIR/vae.log" | grep -oE '\([0-9]+ frames\)' | tr -d '()' | awk '{print $1}')
[ -n "${NFRAMES:-}" ] || { echo "[take-gpu] FAIL: frame count not in vae.log" >&2; tail -5 "$OUTDIR/vae.log" >&2; exit 3; }
echo "[take-gpu] decoded $NFRAMES frames"

# ---- 4. frames -> MP4 + provenance ----
echo "[take-gpu] 4/4 MP4"
mkdir -p "$OUTDIR/ppm"
./build/frames_to_ppm.exe "$OUTDIR/frames.f32" "$NFRAMES" "$H" "$W" "$(cygpath -w "$OUTDIR")/ppm/f" 0 > "$OUTDIR/frames.log" 2>&1
ffmpeg -y -loglevel error -framerate 24 -i "$(cygpath -w "$OUTDIR")/ppm/f_%03d.ppm" \
  -c:v libx264 -crf 14 -pix_fmt yuv420p "$OUTDIR/take.mp4"
{
  echo "prompt: $PROMPT"
  echo "geometry: ${W}x${H} T=$T (latent ${T}x${LH}x${LW}, $NFRAMES frames)"
  echo "text_scale: ${H3_TEXT_SCALE:-1}  embed_cache: $RAW"
  grep -E "Sigmas:|shift_video" "$OUTDIR/dit.log" || true
  grep -E "VAE tiled: .* frames|Done \(tiled" "$OUTDIR/vae.log" || true
} > "$OUTDIR/provenance.txt"
echo "[take-gpu] done: $OUTDIR/take.mp4 ($NFRAMES frames)"
