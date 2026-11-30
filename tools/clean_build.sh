#!/usr/bin/env bash
# clean_build.sh -- reclaim space from WuBuMM's build/ without touching deliverables or binaries.
#
# Why this exists: debug dumps (.bin/.f32/.npy/.tok, 50-300 MB each) accumulate silently and filled the system
# drive to 97%. Every dump in build/ is REGENERABLE by re-running the probe that wrote it; the things that are
# NOT regenerable -- trained models, delivered videos, inspection PNGs, compiled binaries -- are kept.
#
# Usage:  bash tools/clean_build.sh [age_days]   (default 1)
set -u
AGE="${1:-1}"
B="$(cd "$(dirname "$0")/.." && pwd)/build"
[ -d "$B" ] || { echo "no build dir at $B"; exit 1; }
before=$(df --output=avail -m "$B" | tail -1)
echo "purging debug dumps older than ${AGE}d from $B (keeping .mp4/.wav/.png/.exe/.safetensors/.sh/.bat/.md)"
find "$B" -type f \( -name '*.bin' -o -name '*.f32' -o -name '*.npy' -o -name '*.tok' \) -mtime +"$AGE" -delete
# empty directories left behind by tile runs
find "$B" -type d -empty -delete 2>/dev/null
after=$(df --output=avail -m "$B" | tail -1)
echo "reclaimed $((after-before)) MB   (free: ${after} MB)"
du -sh "$B"
