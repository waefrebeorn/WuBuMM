#!/bin/bash
# audio_probe.sh — does the engine actually write the audio latent for this geometry?
set -u
cd /c/Users/eman5/WuBuMM || exit 1
export MSYS2_ARG_CONV_EXCL="*"
if [ ! -x build/h3vk2_pi_tiled_nat3.exe ]; then
  cmd.exe /c "build_tiled.bat 7 24 42 _nat3" > build/_build_nat3.log 2>&1 || { echo "BUILD FAILED"; grep -E "error C" build/_build_nat3.log | head -5; exit 1; }
  grep -q "BUILD OK" build/_build_nat3.log || { echo "no BUILD OK"; exit 1; }
  echo "BUILD OK"
fi

rm -f build/h3_dit_audio_latent.bin
echo "=== audio latent write, audio_rows=74 ==="
H3_ENGINE_LATENT_T=7 H3_ENGINE_LATENT_H=24 H3_ENGINE_LATENT_W=42 H3_AUDIO_ROWS=74 H3_NBLOCKS=2 \
  ./build/h3vk2_pi_tiled_nat3.exe C:/AI_NVMe/models/h3/minimax_h3_pi2step_i8.safetensors 1 \
  build/_ap.bin > build/_ap.log 2>&1
echo "exit=$?"
ls -la build/h3_dit_audio_latent.bin 2>/dev/null | awk '{print "bytes:", $5}'

cat > build/_hdr.py <<'PY'
import struct
try:
    with open('build/h3_dit_audio_latent.bin', 'rb') as f:
        r, c = struct.unpack('ii', f.read(8))
        print('header rows=%d cols=%d  -> %.2f s of audio at 40 fps' % (r, c, r / 2 * 800 / 32000.0))
except FileNotFoundError:
    print('MISSING: the engine did not write the audio latent')
PY
"C:/Users/eman5/WuBuMM/.venv_wubumm/Scripts/python.exe" build/_hdr.py
grep -E "GEOMETRY|audio rows" build/_ap.log | head -3 | cut -c1-130
