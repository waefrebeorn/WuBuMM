#!/usr/bin/env bash
# scripts/render_take.sh — one pi-H3 DWD take, end to end, all C11 + shell.
#
# Chain (no ComfyUI, no Python, no VAE):
#   prompt -> Qwen3-VL-4B encoder (tap 24) -> ClipProj ridge+GELU -> cond [seq][5120]
#          -> positions.txt for that seq -> wubumm_h3_engine (2-step pi-H3 + DWD head)
#          -> per-frame PPM -> PNG
#
# Usage:
#   scripts/render_take.sh "<prompt>" <outdir> <height> <width> <latent_t> [steps]
# Example:
#   scripts/render_take.sh "Live-action, cinematic. [Shot 1] ..." C:/HOT/cache/take01 320 192 4 2
#
# Outputs, in <outdir>:
#   take.ppm + take_NNN.ppm   decoded frames
#   take_NNN.png              same frames, viewable
#   cond.f32 embeds.f32       the conditioning actually used (reproducibility)
#   run.log                   full engine log
set -euo pipefail

PROMPT=${1:?usage: render_take.sh "<prompt>" <outdir> <H> <W> <latent_t> [steps]}
OUTDIR=${2:?}
HH=${3:?height}
WW=${4:?width}
LT=${5:?latent frames}
STEPS=${6:-2}

ENGINE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# Native binaries reject MSYS /d/... paths, so every path handed to an .exe must be the Windows form.
ENGINE_WIN="$(cd "$ENGINE_DIR" && pwd -W)"
WEIGHTS_DIR=${H3_WEIGHTS_DIR:-D:/models/h3_q8_engine}
ADAPTER=${H3_DWD_ADAPTER:-C:/HOT/models/pi3/models/loras/pi_h3_2step_dwd_adapter_int8_convrot.safetensors}
CLIPPROJ=${H3_CLIPPROJ:-D:/code/Wan2GP/ckpts/clipproj/mmh3-4b-ClipProj-celeb-mlp.safetensors}
TEXTENC=${H3_TEXTENC:-D:/engines/ComfyUI/models/text_encoders/qwen3vl_4b_fp8_scaled.safetensors}
MANIFEST="$ENGINE_WIN/build/qwen3vl_4b.manifest.json"

mkdir -p "$OUTDIR"
cd "$ENGINE_DIR"

export PATH="/c/msys64/mingw64/bin:$PATH"

echo "[take] 1/4 text encode (tap 24)"
rm -f build/qwen3vl_4b_embeds_tap.f32   # never let a stale tap file through again
./build/h3_textenc_gpu.exe "$MANIFEST" "$TEXTENC" "$PROMPT" > "$OUTDIR/encode.log" 2>&1
cp build/qwen3vl_4b_embeds_tap.f32 "$OUTDIR/embeds.f32"

echo "[take] 2/4 ClipProj"
./build/clipproj_cond.exe "$OUTDIR/embeds.f32" "$CLIPPROJ" "$OUTDIR/cond.f32" > "$OUTDIR/clipproj.log" 2>&1
SEQ=$(od -An -td4 -N4 "$OUTDIR/cond.f32" | tr -d ' \r\n')
DIM=$(od -An -td4 -j4 -N4 "$OUTDIR/cond.f32" | tr -d ' \r\n')
if [ "$DIM" != "5120" ]; then echo "[take] FAIL: cond dim $DIM != 5120" >&2; exit 2; fi
echo "[take]     cond seq=$SEQ dim=$DIM"

echo "[take] 3/4 packed positions + engine (2-step pi-H3 + DWD)"
LX=$((WW / 16)); LY=$((HH / 16))
./build/gen_h3_positions.exe "$WEIGHTS_DIR" "$SEQ" 4 "$LT" "$LY" "$LX"
H3_WEIGHTS_DIR="$WEIGHTS_DIR" H3_LATENT_T="$LT" H3_PI_STEPS="$STEPS" H3_DWD=1 \
H3_ROPE_PACKED=1 H3_AUDIO_INIT="${H3_AUDIO_INIT:-noise}" H3_DWD_ADAPTER="$ADAPTER" \
H3_DWD_OUT="$OUTDIR/take" \
./build/wubumm_h3_engine.exe "$OUTDIR/cond.f32" "$OUTDIR/latent.f32" "$STEPS" "$HH" "$WW" \
    > "$OUTDIR/run.log" 2>&1

echo "[take] 4/4 frames -> PNG"
# Provenance summary from the run log, so a take never travels without its parameters.
grep -E "RoPE from|Sigma|step [0-9]|DWD decoded|DWD pixels|Denoising done|tokens total" \
    "$OUTDIR/run.log" | sed 's/^/[take]   /'

PPM0="${OUTDIR}/take_000.ppm"
if [ -f "$PPM0" ]; then
    for p in "$OUTDIR"/take_*.ppm; do
        [ -e "$p" ] || continue
        ffmpeg -y -loglevel error -i "$(cygpath -w "$p" 2>/dev/null || echo "$p")" \
            "${p%.ppm}.png" || echo "[take] WARN: png failed for $p" >&2
    done
    N=$(ls "$OUTDIR"/take_*.ppm | wc -l)
    echo "[take] done: $N frames -> $OUTDIR"
else
    echo "[take] FAIL: engine produced no frames; see $OUTDIR/run.log" >&2
    tail -20 "$OUTDIR/run.log" >&2
    exit 3
fi
