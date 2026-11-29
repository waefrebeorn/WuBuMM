#!/usr/bin/env bash
# mv_shots.sh — render the shot list from mv_shots.py (one clip per cut, exact frame counts) and concat.
#
# Every shot uses a face-only band, drawn twice: heavily darkened blur as backdrop, sharp inset on top.
# That is what keeps the source memes' caption text (which includes a slur) off screen.
set -u
IMG="C:/Users/eman5/AppData/Local/hermes/profiles/wubudesk/cache/images"
OUT="C:/Users/eman5/WuBuMM/build/obama/shots"
TSV="${1:-C:/Users/eman5/WuBuMM/build/obama/shots.tsv}"
rm -rf "$OUT"; mkdir -p "$OUT"; : > "$OUT/list.txt"

i=0
while IFS=$'\t' read -r st dur img crop inset z frames; do
  [ -z "${img:-}" ] && continue
  i=$((i + 1))
  n=$(printf "%03d" $i)
  ffmpeg -y -v error -loop 1 -i "$IMG/$img" -filter_complex "\
[0:v]crop=$crop,scale=1440:2560:force_original_aspect_ratio=increase,crop=1440:2560,setsar=1,gblur=sigma=44,eq=brightness=-0.34:saturation=0.40[bg];\
[0:v]crop=$crop,scale=-2:$inset,setsar=1[fg];\
[bg][fg]overlay=(W-w)/2:(H-h)/2[comp];\
[comp]zoompan=z='$z':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d=$frames:s=720x1280:fps=30,vignette=PI/5,format=yuv420p[v]" \
    -map "[v]" -frames:v "$frames" -c:v libx264 -preset veryfast -crf 18 -r 30 "$OUT/n$n.mp4" \
    || echo "SHOT $n FAILED ($img)"
  echo "file '$OUT/n$n.mp4'" >> "$OUT/list.txt"
done < <(tr -d '\r' < "$TSV")

ffmpeg -y -v error -f concat -safe 0 -i "$OUT/list.txt" -c copy "$OUT/bed.mp4"
ffprobe -v error -show_entries format=duration -show_entries stream=width,height,nb_frames -of csv=p=0 "$OUT/bed.mp4"
echo "shots: $i"
