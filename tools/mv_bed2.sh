#!/usr/bin/env bash
# mv_bed2.sh — scenes 3-6 of the picture bed (1-2 already rendered by mv_bed.sh).
set -u
IMG="C:/Users/eman5/AppData/Local/hermes/profiles/wubudesk/cache/images"
OUT="C:/Users/eman5/WuBuMM/build/obama/mv"
mkdir -p "$OUT"

scene () {  # $1 idx  $2 image  $3 crop  $4 frames  $5 zoom-expr  [$6 extra filter]
  local extra="${6:-}"
  ffmpeg -y -v error -loop 1 -i "$IMG/$2" -t $(python -c "print($4/30)") \
    -vf "crop=$3,scale=1440:2560:flags=lanczos,setsar=1,zoompan=z='$5':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d=$4:s=720x1280:fps=30$extra,vignette=PI/5,noise=alls=5:allf=t,format=yuv420p" \
    -c:v libx264 -preset veryfast -crf 18 -r 30 "$OUT/s$1.mp4" || echo "SCENE $1 FAILED"
}

# Scene 3 is the "search" beat: the wide strip is only 419 px tall, so it is darkened and pushed in hard.
scene 3 img_caa1b63171e3.jpg "419:419:430:0"   300 "min(zoom+0.0009,1.3)" ",eq=brightness=-0.12:saturation=0.7"
scene 4 img_f4f6705cb2ad.jpg "452:452:174:0"   300 "min(zoom+0.0006,1.2)"
scene 5 img_0b43e3d50348.jpg "560:560:120:160" 300 "min(zoom+0.0011,1.32)" ",hue=s=0.45"
scene 6 img_92bd9e570ec8.jpg "700:700:50:0"    297 "if(lte(zoom,1.0),1.2,max(1.001,zoom-0.0008))"
echo "scenes 3-6 done"; ls "$OUT"
