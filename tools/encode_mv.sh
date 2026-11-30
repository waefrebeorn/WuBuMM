#!/usr/bin/env bash
# encode_mv.sh -- turn an rgb24 frame dump into a correctly-coloured H.264 MP4.
#
# The trap this exists to prevent: piping full-range RGB into libx264 with a bare `-pix_fmt yuv420p` converts with
# the DEFAULT matrix (BT.601) while tagging BT.709, and leaves color_transfer/primaries "unknown". Players then
# guess, and finished clips look oversaturated / "HDR-ish" even though the pixels are right. Measured round-trip
# after this recipe: cos 0.999193 against the source PNG, per-channel means within 0.004.
#
# Usage: encode_mv.sh <in.rgb24> <W> <H> <fps> <audio|-> <out.mp4> [crf]
set -euo pipefail
IN="$1"; W="$2"; H="$3"; FPS="$4"; AUD="$5"; OUT="$6"; CRF="${7:-14}"
AUDARGS=(); [ "$AUD" != "-" ] && AUDARGS=(-i "$AUD" -shortest -c:a aac -b:a 128k)
ffmpeg -y -loglevel error -f rawvideo -pix_fmt rgb24 -s "${W}x${H}" -r "$FPS" -i "$IN" "${AUDARGS[@]}" \
  -vf "scale=in_range=pc:out_range=tv:out_color_matrix=bt709:flags=accurate_rnd+full_chroma_int,format=yuv420p" \
  -c:v libx264 -crf "$CRF" -tune film \
  -x264-params "colorprim=bt709:transfer=bt709:colormatrix=bt709:range=tv" "$OUT"
ffprobe -v error -select_streams v:0 -show_entries stream=color_range,color_space,color_primaries,color_transfer -of default=nw=1 "$OUT"
