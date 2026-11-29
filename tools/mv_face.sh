#!/usr/bin/env bash
# mv_face.sh — picture bed v2: face-band crop + blurred backdrop + inset.
#
# v1 put the meme text on screen: the source stills carry slur text in the top and bottom bands, and a
# zoom-out revealed it. So every scene now uses only a horizontal BAND of the image that contains face
# and no text, uses that band twice -- heavily blurred as a backdrop, sharp as a centred inset -- which
# also avoids upscaling a narrow band 3x to fill a 720x1280 frame.
set -u
IMG="C:/Users/eman5/AppData/Local/hermes/profiles/wubudesk/cache/images"
OUT="C:/Users/eman5/WuBuMM/build/obama/mv2"
mkdir -p "$OUT"

scene () {  # $1 idx $2 image $3 crop $4 frames $5 zoom $6 inset_h
  ffmpeg -y -v error -loop 1 -i "$IMG/$2" -t "$(python -c "print($4/30)")" -filter_complex "\
[0:v]crop=$3,scale=1440:2560:force_original_aspect_ratio=increase,crop=1440:2560,setsar=1,gblur=sigma=44,eq=brightness=-0.55:saturation=0.32[bg];\
[0:v]crop=$3,scale=-2:$6,setsar=1[fg];\
[bg][fg]overlay=(W-w)/2:(H-h)/2[comp];\
[comp]zoompan=z='$5':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d=$4:s=720x1280:fps=30,vignette=PI/5,format=yuv420p[v]" \
    -map "[v]" -c:v libx264 -preset veryfast -crf 18 -r 30 "$OUT/s$1.mp4" || echo "SCENE $1 FAILED"
}

# bands: y chosen to sit between the text blocks (top caption and bottom caption of each meme)
scene 1 img_0b43e3d50348.jpg "800:400:0:150"  300 "min(zoom+0.0007,1.20)" 1500
scene 2 img_92bd9e570ec8.jpg "800:380:0:100"  300 "if(lte(zoom,1.0),1.16,max(1.001,zoom-0.0006))" 1500
scene 3 img_caa1b63171e3.jpg "1280:300:0:60"  300 "min(zoom+0.0009,1.26)" 1300
scene 4 img_f4f6705cb2ad.jpg "800:300:0:30"   300 "min(zoom+0.0006,1.18)" 1300
scene 5 img_0b43e3d50348.jpg "800:340:0:180"  300 "min(zoom+0.0011,1.30)" 1500
scene 6 img_92bd9e570ec8.jpg "800:360:0:120"  297 "if(lte(zoom,1.0),1.18,max(1.001,zoom-0.0008))" 1500
echo "bed v2 done"; ls "$OUT"
