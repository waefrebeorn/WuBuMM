#!/bin/bash
# Music3 generation — uses diffusers pipeline + our RVC for voice
# Usage: bash tools/generate_music3.sh "your lyrics here" [output.wav]
set -e
export PATH="/c/msys64/mingw64/bin:/c/msys64/usr/bin:$PATH"
cd /c/Users/eman5/WuBuMM

# Kill PYTHONPATH leak from Hermes
unset PYTHONPATH

LYRICS="${1:-A soulful blues track about a father learning to love}"
OUTPUT="${2:-build/cleveland_song.wav}"

echo "=== Music3: Generating audio ==="
echo "Output: $OUTPUT"

.venv_wubumm/Scripts/python.exe tools/wubumm_music3_generate.py "$LYRICS" "$OUTPUT"

echo "=== Done: $OUTPUT ==="
