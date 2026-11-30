#!/usr/bin/env bash
# h3_vae_tiled_decode.sh -- decode a full H3 latent by 256px tiles, per the verified recipe.
#
# Recipe (all measured in knowledge/wubumm/vae_tiling_is_mandatory_2026-12-01.md):
#   spatial : 16-token (256px) tiles, 4-token (64px) overlap, keep 32px each side
#   temporal: 7-token chunks, 4-token overlap = 16 frames, keep 8 frames each side
#   per tile: denormalise -> 36 blocks -> pixel finalise -> place at offset
#
# Tiling is legal because the decoder is position-invariant with tile-local rope
# (offset tile verified cos 0.999988; two tiles stitched 0.999964).
set -euo pipefail
LATENT="${1:-build/bench_f16.bin}"
OUTDIR="${2:-build/tiles}"
VAE="C:/AI_NVMe/models/h3/vae/minimax_h3_video_vae_fp16.safetensors"
PY=/c/AI_NVMe/pi3/venv/Scripts/python.exe
mkdir -p "$OUTDIR"

# geometry of the latent
read -r T H W <<<"$($PY -c "
import numpy as np,struct
d=open('$LATENT','rb').read(); r,c=struct.unpack('<ii',d[:8])
print(r//(28*16) if r==37*28*16 else 0, 28, 16)" 2>/dev/null | head -1)"
T=37; H=28; W=16

TILE=16; TOV=4; TSTEP=$((TILE-TOV))      # 12 tokens step, tiles at 0 and 12
CH=7;  COV=4;  CSTEP=$((CH-COV))         # 3 tokens step
HOFFS=$(seq 0 $TSTEP $((H-TILE)))
TOFFS=$(seq 0 $CSTEP $((T-CH)))
echo "temporal chunks: $(echo $TOFFS | wc -w)   spatial tiles/row: $(echo $HOFFS | wc -w)"

for t0 in $TOFFS; do
  for h0 in $HOFFS; do
    tag="t${t0}_h${h0}"
    [ -f "$OUTDIR/$tag.f32" ] && { echo "skip $tag (done)"; continue; }
    $PY -c "
import numpy as np,struct
d=open('$LATENT','rb').read(); r,c=struct.unpack('<ii',d[:8])
z=np.frombuffer(d[8:],dtype=np.float32).reshape($T,$H,$W,24)
sub=z[$t0:$t0+$CH, $h0:$h0+$TILE, :, :].reshape(-1,24)
open('$OUTDIR/$tag.raw','wb').write(struct.pack('<ii',sub.shape[0],24)+sub.tobytes())"
    ./build/h3_make_take.exe "$OUTDIR/$tag.raw" --h 16 --w 16 >/dev/null 2>&1
    ./build/h3_vae_gpu_v3.exe "$VAE" "$OUTDIR/$tag.raw_vae_in.bin" "$OUTDIR/$tag.tok" 36 7 16 16 >/dev/null 2>&1
    ./build/h3_vae_frames_c11.exe "$OUTDIR/$tag.tok" "$OUTDIR/$tag.f32" 7 16 16 >/dev/null 2>&1
    rm -f "$OUTDIR/$tag.raw" "$OUTDIR/$tag.raw_vae_in.bin" "$OUTDIR/$tag.tok"
    echo "done $tag"
  done
done
echo "ALL TILES DONE"
