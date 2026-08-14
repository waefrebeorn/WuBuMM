#!/usr/bin/env bash
# WuBuMM — MiniMax-H3 text-to-audio-video via stable-diffusion.cpp (Vulkan build)
# Usage: bash wubumm_h3.sh "your cinematic prompt" out/name
set -e
SD=/d/1aivoice/WuBuMM/stable-diffusion.cpp/build/bin/sd-cli.exe
M=/d/1aivoice/WuBuMM/models/MiniMax-H3
OUT="${2:-out/h3_clip.avi}"

export PATH="/c/msys64/mingw64/bin:/c/msys64/usr/bin:$PATH"
export MSYS_NO_PATHCONV=1

# sd-cli.exe is a NATIVE Windows binary: it CANNOT read MSYS /d/... paths.
# Convert to native D:/... (forward-slash native paths work fine).
SDN="$(cygpath -m "$SD")"
MN="$(cygpath -m "$M")"
OUTN="$(cygpath -m "$OUT")"

# Resolve the actually-downloaded GGUF files (quants may differ)
DIFF=$(ls "$M"/minimax_h3_fl2va*_pruned-UD-Q2_K_XL.gguf "$M"/minimax_h3_fl2va*.gguf 2>/dev/null | head -1)
ENC=$(ls "$M"/qwen3vl_32b_minimax_h3-Q2_K_M.gguf "$M"/qwen3vl_32b_minimax_h3*.gguf 2>/dev/null | head -1)
VAE=$(ls "$M"/ComfyVAE/vae/minimax_h3_video_vae_fp16.safetensors "$M"/ComfyVAE/vae/minimax_h3_video_vae*.safetensors 2>/dev/null | head -1)
AVAE=$(ls "$M"/ComfyVAE/vae/minimax_h3_audio_vae_fp32.safetensors "$M"/ComfyVAE/vae/minimax_h3_audio_vae*.safetensors 2>/dev/null | head -1)
DIFFN="$(cygpath -m "$DIFF")"; ENCN="$(cygpath -m "$ENC")"
VAEN="$(cygpath -m "$VAE")"; AVAEN="$(cygpath -m "$AVAE")"

echo "diff=$DIFFN"; echo "enc=$ENCN"; echo "vae=$VAEN"; echo "avae=$AVAEN"
[ -n "$DIFF" ] && [ -n "$ENC" ] && [ -n "$VAE" ] && [ -n "$AVAE" ] || { echo "MISSING WEIGHTS"; exit 1; }

"$SDN" -M vid_gen \
  --diffusion-model "$DIFFN" \
  --vae "$VAEN" \
  --audio-vae "$AVAEN" \
  --llm "$ENCN" \
  --backend te=cpu \
  -p "${1:-a red fox trotting through falling snow, cinematic}" \
  --cfg-scale 1.0 -v -W 864 -H 480 \
  --diffusion-fa --offload-to-cpu --rng cpu \
  --fps 24 --video-frames 56 \
  -o "$OUTN"
echo "H3 DONE: $OUTN"
