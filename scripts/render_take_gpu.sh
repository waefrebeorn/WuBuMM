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
# The DiT takes latent geometry at RUNTIME (H3_LATENT_T/H/W env, one exe for all shapes).
#
# Env overrides: H3_TEXTENC_CKPT, H3_DIT_CKPT, H3_VAE_CKPT, H3_TEXT_SCALE (default 1),
#                H3_TOKENIZER_JSON (default D:/models/qwen3vl_4b/tokenizer.json)
# Conditioning (all optional, passed to the DiT):
#   H3_TEXTENC_SERVE=1     resident text-encoder daemon (preload once, ~6 s/prompt after;
#                          pidfile build/textenc_serve.pid, FIFO build/textenc_fifo)
#   H3_REF_PIXELS=f32      reference pixels [T,3,H,W] 0..1 (GPU-encoded here; kind=image iff
#                          T==1) + H3_REF_PIXELS_T/H/W (required loud); H3_REF_PRUNE=rate
#                          (CodecOPSD priority drop for video refs, default 0.7; "-" = off)
#   H3_REF_LATENT/...      pre-encoded ref latent(s) instead (comma lists; see DiT env docs)
#   H3_COND_PIXELS=f32     first-frame pixels [1,3,H,W] + H3_COND_PIXELS_DIMS=HxW (FL2VA lock)
#   H3_LORA=path           CodecOPSD LoRA fold (f32 path only: H3_DIT_I4=0)
set -eu
cd "$(dirname "$0")/.."

PROMPT="${1:?prompt required}"
# Production prompt format (LakonLab/episodic convention), opt-in: bare prompts stay the
# proven default. H3_SOUNDSCAPE / H3_MUSIC append their sections when set.
if [ "${H3_PROMPT_FORMAT:-}" = "prod" ]; then
  PROMPT="integrated_multimodal_description: [Shot 1] $PROMPT"
  [ -n "${H3_SOUNDSCAPE:-}" ] && PROMPT="$PROMPT
overall_soundscape: $H3_SOUNDSCAPE"
  [ -n "${H3_MUSIC:-}" ] && PROMPT="$PROMPT
non_diegetic_music: $H3_MUSIC"
  echo "[take-gpu] prompt formatter: prod (integrated_multimodal_description)"
fi
OUTDIR="${2:?outdir required}"
W="${3:-1248}"; H="${4:-704}"; T="${5:-7}"

if [ $((T % 5)) -ne 2 ]; then echo "[take-gpu] FAIL: LATENT_T=$T not in 5k+2 lattice (2,7,12,...)" >&2; exit 2; fi
if [ $((W % 32)) -ne 0 ] || [ $((H % 32)) -ne 0 ]; then echo "[take-gpu] FAIL: W/H must be multiples of 32 (got ${W}x${H})" >&2; exit 2; fi
LW=$((W / 16)); LH=$((H / 16))

TEXTENC_CKPT="${H3_TEXTENC_CKPT:-D:/code/Wan2GP/ckpts/Qwen3-VL-32B-Instruct/Qwen3-VL-32B-Instruct-layer50_quanto_bf16_int8.safetensors}"
MANIFEST32="build/qwen3vl32.manifest.json"
DIT_CKPT="${H3_DIT_CKPT:-C:/HOT/models/minimax_h3_pi2step_f16_ref.safetensors}"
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

# ---- 0. reference / keyframe conditioning (optional): pixels -> GPU VAE encode -> DiT envs ----
build_enc_tools() {
  if [ ! -f ./build/h3_vae_enc_gpu.exe ]; then
    echo "[take-gpu] building VAE encoder (one-time)"
    PATH="/c/msys64/mingw64/bin:$PATH" TMP="$PWD/build/tmp" TEMP="$PWD/build/tmp" TMPDIR="$PWD/build/tmp" \
      cc -O2 -mavx2 -Isrc -Iinclude -o build/h3_vae_enc_gpu.exe tools/h3_vae_enc_gpu.c src/wubumm_vk2.c \
      src/wubumm_safetensors.c src/h3vk2_wload.c src/wubumm_vk_arena.c src/wubumm_convrot.c \
      src/wubumm_vae_temporal.c src/wubumm_vae_tiles.c -lvulkan-1 -lwinmm -lm \
      > "$OUTDIR/enc_build.log" 2>&1 || { echo "[take-gpu] FAIL: encoder build (see $OUTDIR/enc_build.log)" >&2; exit 4; }
  fi
  if [ ! -f ./build/h3_ref_prune.exe ]; then
    PATH="/c/msys64/mingw64/bin:$PATH" TMP="$PWD/build/tmp" TEMP="$PWD/build/tmp" TMPDIR="$PWD/build/tmp" \
      cc -O2 -std=c11 -o build/h3_ref_prune.exe tools/h3_ref_prune.c -lm \
      > "$OUTDIR/prune_build.log" 2>&1 || { echo "[take-gpu] FAIL: prune build" >&2; exit 4; }
  fi
}
if [ -n "${H3_REF_PIXELS:-}" ]; then
  build_enc_tools
  : "${H3_REF_PIXELS_T:?H3_REF_PIXELS requires H3_REF_PIXELS_T/H/W (latent dims are not guessable)}"
  : "${H3_REF_PIXELS_H:?H3_REF_PIXELS requires H3_REF_PIXELS_T/H/W}"
  : "${H3_REF_PIXELS_W:?H3_REF_PIXELS requires H3_REF_PIXELS_T/H/W}"
  if [ "$H3_REF_PIXELS_T" = "1" ]; then KIND=image; DROP="-"; else KIND=video; DROP="${H3_REF_PRUNE:-0.7}"; fi
  if [ "$DROP" != "-" ]; then
    ./build/h3_ref_prune.exe "$H3_REF_PIXELS" "$H3_REF_PIXELS_T" "$H3_REF_PIXELS_H" "$H3_REF_PIXELS_W" \
      "$KIND" "$DROP" "$OUTDIR/ref_mask.u8" > "$OUTDIR/prune.log" 2>&1 \
      || { echo "[take-gpu] FAIL: ref prune (see $OUTDIR/prune.log)" >&2; exit 4; }
    export H3_REF_MASK="$OUTDIR/ref_mask.u8"
  fi
  LT=$(( 1 + (H3_REF_PIXELS_T - 1 + 3) / 4 )); LH2=$(( H3_REF_PIXELS_H / 16 )); LW2=$(( H3_REF_PIXELS_W / 16 ))
  # RefPacks-style encode cache: keyed by pixel content + geometry + encoder build + ckpt path.
  mkdir -p build/ref_cache
  RKEY=$( { md5sum "$H3_REF_PIXELS" | cut -d' ' -f1; echo "${H3_REF_PIXELS_T}x${H3_REF_PIXELS_H}x${H3_REF_PIXELS_W}"; md5sum ./build/h3_vae_enc_gpu.exe 2>/dev/null | cut -c1-12; echo "$VAE_CKPT"; } | sha256sum | cut -c1-24)
  RCACHE="build/ref_cache/ref_${RKEY}.f32"
  if [ -f "$RCACHE" ]; then
    cp "$RCACHE" "$OUTDIR/ref_latent.f32"
    echo "[take-gpu] 0/4 ref encode CACHED (${RKEY})"
  else
    timeout 1800 ./build/h3_vae_enc_gpu.exe "$VAE_CKPT" "$H3_REF_PIXELS" "$RCACHE" \
      "$H3_REF_PIXELS_T" "$H3_REF_PIXELS_H" "$H3_REF_PIXELS_W" > "$OUTDIR/ref_encode.log" 2>&1 \
      || { echo "[take-gpu] FAIL: ref encode (see $OUTDIR/ref_encode.log)" >&2; exit 4; }
    cp "$RCACHE" "$OUTDIR/ref_latent.f32"
  fi
  export H3_REF_LATENT="$OUTDIR/ref_latent.f32" H3_REF_KIND="$KIND" H3_REF_DIMS="${LT}x${LH2}x${LW2}"
  echo "[take-gpu] 0/4 ref conditioning: kind=$KIND latent ${LT}x${LH2}x${LW2} mask=${H3_REF_MASK:-none}"
fi
if [ -n "${H3_COND_PIXELS:-}" ]; then
  build_enc_tools
  : "${H3_COND_PIXELS_DIMS:?H3_COND_PIXELS requires H3_COND_PIXELS_DIMS=HxW}"
  CH=${H3_COND_PIXELS_DIMS%x*}; CW=${H3_COND_PIXELS_DIMS##*x}
  mkdir -p build/ref_cache
  CKEY=$( { md5sum "$H3_COND_PIXELS" | cut -d' ' -f1; echo "cond ${CH}x${CW}"; md5sum ./build/h3_vae_enc_gpu.exe 2>/dev/null | cut -c1-12; echo "$VAE_CKPT"; } | sha256sum | cut -c1-24)
  CCACHE="build/ref_cache/cond_${CKEY}.f32"
  if [ -f "$CCACHE" ]; then
    cp "$CCACHE" "$OUTDIR/cond_latent.f32"
    echo "[take-gpu] 0/4 keyframe encode CACHED (${CKEY})"
  else
    timeout 600 ./build/h3_vae_enc_gpu.exe "$VAE_CKPT" "$H3_COND_PIXELS" "$CCACHE" \
      1 "$CH" "$CW" > "$OUTDIR/cond_encode.log" 2>&1 \
      || { echo "[take-gpu] FAIL: cond encode (see $OUTDIR/cond_encode.log)" >&2; exit 4; }
    cp "$CCACHE" "$OUTDIR/cond_latent.f32"
  fi
  export H3_COND_LATENT="$OUTDIR/cond_latent.f32"
  echo "[take-gpu] 0/4 keyframe conditioning: frame ${H3_COND_FRAME:-0} (${CH}x${CW})"
fi

# ---- 1. text encode (cached by prompt hash; header stripped to DiT raw format) ----
HASH=$(printf '%s|%s' "$PROMPT" "$(md5sum build/h3_textenc_gpu.exe 2>/dev/null | cut -c1-12)" | sha256sum | cut -c1-16)
RAW="build/embed_cache/${HASH}_x${H3_TEXT_SCALE:-1}.rawbin"
if [ ! -f "$RAW" ]; then
  echo "[take-gpu] 1/4 text encode (32B, tap 50) prompt=$HASH"
  rm -f build/qwen3vl_4b_embeds_tap.f32   # never let a stale tap through (loud at the cp)
  if [ -n "${H3_TEXTENC_SERVE:-}" ]; then
    PIDF=build/textenc_serve.pid; PF=build/textenc_prompts.txt
    if [ ! -f "$PIDF" ] || ! kill -0 "$(cat "$PIDF" 2>/dev/null)" 2>/dev/null; then
      touch "$PF"
      H3_TEXTENC_SERVE=1 H3_TEXTENC_PROMPT_FILE="$PF" nohup ./build/h3_textenc_gpu.exe "$MANIFEST32" "$TEXTENC_CKPT" \
        < /dev/null > build/textenc_serve.log 2>&1 &
      echo $! > "$PIDF"; echo "[take-gpu] textenc serve daemon started (pid $(cat "$PIDF"), preload ~90 s)"
    fi
    rm -f "$OUTDIR/tap_raw.f32"
    # The daemon is a native Windows exe: the tap path in the prompt line must be C:/ style
    # (an MSYS /c/ path fails its fopen and the daemon exits silently). Prompts go through
    # a regular appended file (MSYS FIFOs read as EOF for native exes).
    TAPW=$(printf '%s' "$OUTDIR/tap_raw.f32" | sed 's|^/c/|C:/|; s|^/d/|D:/|')
    printf '%s\t%s\n' "$TAPW" "$PROMPT" >> "$PF"
    for _ in $(seq 1 600); do [ -s "$OUTDIR/tap_raw.f32" ] && break; sleep 1; done
    [ -s "$OUTDIR/tap_raw.f32" ] || { echo "[take-gpu] FAIL: serve daemon produced no tap (see build/textenc_serve.log)" >&2; exit 2; }
    cp "$OUTDIR/tap_raw.f32" build/qwen3vl_4b_embeds_tap.f32
    # Stop the daemon before the DiT: its 22.7 GB VirtualLock'd resident set starves the
    # DiT's streaming (measured: block loads 0.5 s -> 25 s under RAM pressure). Next take
    # pays a ~12 s warm-cache preload -- far cheaper than the thrash.
    kill "$(cat "$PIDF" 2>/dev/null)" 2>/dev/null || true; rm -f "$PIDF"
  else
    ./build/h3_textenc_gpu.exe "$MANIFEST32" "$TEXTENC_CKPT" "$PROMPT" > "$OUTDIR/encode.log" 2>&1
  fi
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
export H3_RESIDENT_IMAGE="${H3_RESIDENT_IMAGE:-0}"  # whole checkpoint into committed RAM at open (memcpy-speed serving; needs LOW WS pin). OFF by default: 37GB commit + 720p staging allocs blew the commit limit (measured segfault). Arena+pin below is the safe 720p path.
if [ "$H3_RESIDENT_IMAGE" = "1" ]; then export H3_WS_MIN_MB="${H3_WS_MIN_MB:-8000}"; else export H3_WS_MIN_MB="${H3_WS_MIN_MB:-45000}"; export H3_ST_ARENA="${H3_ST_ARENA:-1}"; fi
export H3_R2X="${H3_R2X:-0}"        # hive-staged weight uploads; OPT-IN: intermittent livelock observed
                                      # (native480gtr step2 blk28: worker/main ready-flag race, 300s fence
                                      # waits stack -> 1500s timeout). Bit-identical when it completes.
export H3_I4_CACHE="${H3_I4_CACHE:-$PWD/build/i4cache}"        # i4 pack cache dir: first run packs, later runs stream ~6GB not 40GB (H3_DIT_I4=0 -> fp16 path)
mkdir -p "$H3_I4_CACHE"
if [ "${H3_DIT_I4:-1}" = "0" ]; then export H3_I4_CACHE=0; fi
S=$(date +%s)
# Native exes need C:/-style paths (MSYS /c/... does not resolve through `timeout`); shell keeps $OUTDIR.
OUTDIR_WIN=$(cygpath -m "$OUTDIR" 2>/dev/null || echo "$OUTDIR")
# DWD zero-VAE decode (H3_DWD=1): fold the DWD adapter into the DiT (pi3 path, f32 weights)
# and dump final-norm features for the Sol-head decoder in section 3. Verified end-to-end
# @256p (DWD vs FCN cos 0.958 on the folded latent; head vs torch oracle cos 0.999999983).
if [ "${H3_DWD:-0}" = "1" ]; then
  export H3_DWD_ADAPTER="${H3_DWD_ADAPTER:-C:/HOT/models/pi_h3_2step_dwd_adapter.safetensors}"
  export H3_PI3_ADAPTER="$H3_DWD_ADAPTER" H3_PI3_SCALE="${H3_PI3_SCALE:-1.0}"
  export H3_PI3_GPU_FOLD="${H3_PI3_GPU_FOLD:-1}"   # Vulkan delta fold (127s vs 203s @256p, cos-verified vs numpy)
  # Folded i4 pack cache (DRAFT tier, H3_PI3_PACK=1): first run folds+packs fc1/fc2 to disk,
  # later runs load packs (fast) but i4 quant degrades quality vs the f16 fold (measured
  # @256p: face smear). Production DWD takes use the GPU f16 fold above; packs are QC-only.
  if [ "${H3_PI3_PACK:-0}" = "1" ]; then
    export H3_PI3_PACK_DIR="${H3_PI3_PACK_DIR:-C:/HOT/models/packcache}"
    mkdir -p "$(cygpath -u "$H3_PI3_PACK_DIR" 2>/dev/null || echo "$H3_PI3_PACK_DIR")"
    export H3_I4_CACHE="$H3_PI3_PACK_DIR" H3_GEMM_I4G=1
    _adpsz=$(stat -c%s "$H3_DWD_ADAPTER" 2>/dev/null || echo 0)
    _adpmt=$(stat -c%Y "$H3_DWD_ADAPTER" 2>/dev/null || echo 0)
    _scm=$(awk -v s="${H3_PI3_SCALE:-1.0}" 'BEGIN{printf "%d", s*1000}')
    export H3_I4_CACHE_STAMP="pi3${_adpsz}_${_adpmt}_${_scm}"
    echo "[take-gpu] DWD pack-cache DRAFT mode (i4 folded packs)"
  fi
  export H3_DWD_FEATURES_OUT="$OUTDIR_WIN/dwd_feat.f32"
  echo "[take-gpu] DWD mode: adapter fold on (GPU f16 fold; i4 packs bypassed unless H3_PI3_PACK=1)"
fi
if [ "${H3_LBH:-0}" = "1" ]; then
  # Two-stage LBH v2: FULL low-res sampling (step 1+2, clean x0) -> bilinear latent
  # resize -> re-noise to sigma1 (0.8653; mid-state resize destroys the noise spectrum
  # and melts, measured) -> resume step 2 at target res. Audio renoised identically.
  LBH_H="${H3_LBH_H:-30}"; LBH_W="${H3_LBH_W:-54}"
  echo "[take-gpu] LBH phase 1: full sampling at latent ${LBH_H}x${LBH_W} (target ${LH}x${LW})"
  H3_LATENT_H="$LBH_H" H3_LATENT_W="$LBH_W" H3_DIT_EXIT_AFTER_STEP=2 H3_DIT_STATE_OUT="$OUTDIR_WIN/lbh_" \
    timeout 1800 "$DIT_EXE" "$DIT_CKPT" 2 "$OUTDIR_WIN/latent_unused.bin" > "$OUTDIR/dit_p1.log" 2>&1 \
    || { echo "[take-gpu] FAIL: LBH phase 1 (see dit_p1.log)" >&2; tail -5 "$OUTDIR/dit_p1.log" >&2; exit 3; }
  ./build/h3_latent_resize.exe "$OUTDIR_WIN/lbh_patches.f32" "$OUTDIR_WIN/lbhr_patches.f32" "$LH" "$LW" 0.8653 "${H3_LBH_SEED:-777}" \
    || { echo "[take-gpu] FAIL: latent resize" >&2; exit 3; }
  ./build/h3_latent_resize.exe --audio "$OUTDIR_WIN/lbh_audio.f32" "$OUTDIR_WIN/lbhr_audio.f32" 0.8653 "${H3_LBH_SEED:-777}" \
    || { echo "[take-gpu] FAIL: audio renoise" >&2; exit 3; }
  echo "[take-gpu] LBH phase 2: resume step 2 at latent ${LH}x${LW}"
  H3_DIT_RESUME_STATE="$OUTDIR_WIN/lbhr" H3_DIT_START_STEP=1 \
    timeout 1800 "$DIT_EXE" "$DIT_CKPT" 2 "$OUTDIR_WIN/latent.bin" > "$OUTDIR/dit.log" 2>&1
else
  timeout 1800 "$DIT_EXE" "$DIT_CKPT" 2 "$OUTDIR_WIN/latent.bin" > "$OUTDIR/dit.log" 2>&1
fi
echo "[take-gpu] DiT done in $(( $(date +%s) - S ))s"
grep -E "Sigmas:|text_len=" "$OUTDIR/dit.log" | sed 's/^/[take-gpu]   /' || true

# ---- 3. decode: DWD zero-VAE head (H3_DWD=1) or tiled FCN VAE ----
if [ "${H3_DWD:-0}" = "1" ]; then
  echo "[take-gpu] 3/4 DWD zero-VAE decode (Sol head, no video VAE)"
  if [ ! -f ./build/h3_dwd_sol.exe ]; then
    echo "[take-gpu] building DWD decoder (one-time)"
    PATH="/c/msys64/mingw64/bin:$PATH" TMP="$PWD/build/tmp" TEMP="$PWD/build/tmp" TMPDIR="$PWD/build/tmp" \
      /c/msys64/mingw64/bin/gcc -O2 -std=c11 -Isrc tools/h3_dwd_sol.c src/wubumm_vk2.c src/wubumm_safetensors.c \
      src/h3vk2_f16.c src/wubumm_convrot.c -o build/h3_dwd_sol.exe -lwinmm -L"C:/VulkanSDK/1.4.357.0/Lib" -lvulkan-1 \
      > "$OUTDIR/dwd_build.log" 2>&1 || { echo "[take-gpu] FAIL: DWD decoder build (see dwd_build.log)" >&2; exit 4; }
  fi
  timeout 1200 ./build/h3_dwd_sol.exe "$H3_DWD_ADAPTER" "$OUTDIR_WIN/dwd_feat.f32" "$OUTDIR_WIN/frames.f32" \
    "$T" "$LH" "$LW" > "$OUTDIR/dwd.log" 2>&1 \
    || { echo "[take-gpu] FAIL: DWD decode (see dwd.log)" >&2; tail -5 "$OUTDIR/dwd.log" >&2; exit 3; }
  NFRAMES=$(grep -oE 'frames .3.\[[0-9]+\]' "$OUTDIR/dwd.log" | grep -oE '[0-9]+' | tail -1)
  [ -n "${NFRAMES:-}" ] || { echo "[take-gpu] FAIL: frame count not in dwd.log" >&2; tail -5 "$OUTDIR/dwd.log" >&2; exit 3; }
  echo "[take-gpu] decoded $NFRAMES frames (DWD)"
else
  echo "[take-gpu] 3/4 VAE tiled decode"
  timeout 900 ./build/h3_vae_gpu.exe "$VAE_CKPT" "$OUTDIR_WIN/latent.bin" "$OUTDIR_WIN/frames.f32" 36 "$T" "$LH" "$LW" > "$OUTDIR/vae.log" 2>&1
  NFRAMES=$(grep 'Done (tiled' "$OUTDIR/vae.log" | grep -oE '\([0-9]+ frames\)' | tr -d '()' | awk '{print $1}')
  [ -n "${NFRAMES:-}" ] || { echo "[take-gpu] FAIL: frame count not in vae.log" >&2; tail -5 "$OUTDIR/vae.log" >&2; exit 3; }
  echo "[take-gpu] decoded $NFRAMES frames"
fi

# ---- 4. frames -> MP4 + provenance ----
echo "[take-gpu] 4/4 MP4"
mkdir -p "$OUTDIR/ppm"
./build/frames_to_ppm.exe "$OUTDIR_WIN/frames.f32" "$NFRAMES" "$H" "$W" "$(cygpath -w "$OUTDIR")/ppm/f" 0 > "$OUTDIR/frames.log" 2>&1
ffmpeg -y -loglevel error -framerate 24 -i "$(cygpath -w "$OUTDIR")/ppm/f_%03d.ppm" \
  -c:v libx264 -crf 14 -pix_fmt yuv420p "$OUTDIR_WIN/take.mp4"

# ---- 4b. audio decode + mux (H3 native stereo @32kHz; H3_AUDIO=0 skips) ----
if [ "${H3_AUDIO:-1}" != "0" ] && [ -f build/h3_dit_audio_latent.bin ]; then
  cp build/h3_dit_audio_latent.bin "$OUTDIR/audio_latent.bin"
  if ./build/h3_audio_dec_main.exe "${H3_AUDIO_VAE:-D:/models/h3_refs/MiniMax-H3-audio_vae_fp32.safetensors}" "$OUTDIR_WIN/audio_latent.bin" "$OUTDIR_WIN/audio.wav" > "$OUTDIR/audio.log" 2>&1; then
    ffmpeg -y -loglevel error -i "$OUTDIR_WIN/take.mp4" -i "$OUTDIR_WIN/audio.wav" \
      -c:v copy -c:a aac -b:a 128k -shortest "$OUTDIR_WIN/take_mux.mp4" \
      && mv "$OUTDIR/take_mux.mp4" "$OUTDIR/take.mp4" \
      && echo "[take-gpu] audio muxed (native stereo)"
  else
    echo "[take-gpu] WARN: audio decode failed (see audio.log); video-only take kept" >&2
  fi
fi
{
  echo "prompt: $PROMPT"
  echo "geometry: ${W}x${H} T=$T (latent ${T}x${LH}x${LW}, $NFRAMES frames)"
  echo "text_scale: ${H3_TEXT_SCALE:-1}  embed_cache: $RAW"
  grep -E "Sigmas:|shift_video" "$OUTDIR/dit.log" || true
  grep -E "REF:|COND:|LORA:" "$OUTDIR/dit.log" || true
  [ -f "$OUTDIR/vae.log" ] && grep -E "VAE tiled: .* frames|Done.tiled" "$OUTDIR/vae.log" || true
  [ -f "$OUTDIR/dwd.log" ] && grep -E "frames .3." "$OUTDIR/dwd.log" || true
} > "$OUTDIR/provenance.txt"
echo "[take-gpu] done: $OUTDIR/take.mp4 ($NFRAMES frames)"
