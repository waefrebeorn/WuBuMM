#!/usr/bin/env bash
# mv_bed.sh — picture bed for the Obama Maxxing MV, cut to the measured phrase windows.
# SlopCannon law: warp the picture, never the song. The song's master audio is muxed untouched later.
set -u
IMG="C:/Users/eman5/AppData/Local/hermes/profiles/wubudesk/cache/images"
OUT="C:/Users/eman5/WuBuMM/build/obama/mv"
mkdir -p "$OUT"

# One still per scene, cropped to the FACE ONLY -- the source memes carry slur text in the top and
# bottom bands, and that text must never reach a frame of ours.
scene () {  # $1 idx  $2 image  $3 crop  $4 frames  $5 zoom-expr
  ffmpeg -y -v error -loop 1 -i "$IMG/$2" -t $(python -c "print($4/30)") \
    -vf "crop=$3,scale=1440:2560:flags=lanczos,setsar=1,zoompan=z='$5':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d=$4:s=720x1280:fps=30,vignette=PI/5,noise=alls=5:allf=t,format=yuv420p" \
    -c:v libx264 -preset veryfast -crf 18 -r 30 "$OUT/s$1.mp4" || echo "SCENE $1 FAILED"
}

scene 1 img_0b43e3d50348.jpg "640:640:80:120" 300 "min(zoom+0.0007,1.22)"
scene 2 img_92bd9e570ec8.jpg "620:620:90:40"  300 "if(lte(zoom,1.0),1.18,max(1.001,zoom-0.0006))"
echo "scenes 1-2 done"; ls "$OUT"
