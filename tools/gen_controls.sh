#!/usr/bin/env bash
# gen_controls.sh -- regenerate the engine's reference data from ONE build, and stamp every artifact with that
# build's identity.
#
# WHY THIS EXISTS. Tonight a 448 latent produced by yesterday's binary was treated as the "known-good control"
# while a 768 latent from today's binary was being called broken. Two different builds, compared as if they were
# one experiment, which is exactly the sanity problem this script removes: an artifact that does not say which
# binary made it cannot be compared to anything.
#
# Every run writes build/data/<tag>/ containing
#   latent.bin      the engine's output latent (f32, 2-word header then [T,H,W,C])
#   take.log        the engine log
#   meta.json       git rev, exe path + sha256, geometry, prompt, seed, steps, lag-1 correlation, timestamp
# and appends the same record to build/data/manifest.jsonl.
#
# Usage: tools/gen_controls.sh [--steps N] [--seed N] [--prompt TEXT]
set -u

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO" || exit 1

STEPS=2
SEED=7
PROMPT="close-up portrait of a man, warm rim light, cinematic, shallow depth of field"
while [ $# -gt 0 ]; do
    case "$1" in
        --steps)  STEPS="$2"; shift 2 ;;
        --seed)   SEED="$2"; shift 2 ;;
        --prompt) PROMPT="$2"; shift 2 ;;
        *) echo "unknown arg $1" >&2; exit 2 ;;
    esac
done

OUT="build/data"
mkdir -p "$OUT"
GITREV="$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
STAMP="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

# tag | LATENT_T | LATENT_H | LATENT_W | engine exe
GEOMS="
448|7|16|28|build/h3vk2_pi_tiled_448.exe
768|7|48|84|build/h3vk2_pi_tiled_768.exe
"

run_one() {
    tag="$1"; T="$2"; H="$3"; W="$4"; ENGINE="$5"
    dir="$OUT/$tag"
    mkdir -p "$dir"

    if [ ! -f "$ENGINE" ]; then
        echo "$tag: MISSING ENGINE $ENGINE" | tee "$dir/meta.json"
        return 1
    fi
    EXE_SHA="$(sha256sum "$ENGINE" | cut -d' ' -f1)"
    EXE_TS="$(date -u -r "$ENGINE" +%Y-%m-%dT%H:%M:%SZ 2>/dev/null || echo unknown)"

    echo "=== $tag: $ENGINE (sha ${EXE_SHA:0:16}, built $EXE_TS)"
    rm -f "$dir/latent.bin" "$dir/take.log"
    H3_ENGINE_LATENT_T="$T" H3_ENGINE_LATENT_H="$H" H3_ENGINE_LATENT_W="$W" \
        ./build/h3_take.exe "$PROMPT" --steps "$STEPS" --seed "$SEED" \
            --h "$H" --w "$W" --engine "$ENGINE" --out "$dir/take" > "$dir/take.log" 2>&1
    rc=$?
    if [ $rc -ne 0 ]; then
        echo "$tag: take FAILED rc=$rc (see $dir/take.log)"
        printf '{"tag":"%s","status":"failed","rc":%s,"git":"%s","engine":"%s","engine_sha256":"%s","engine_built":"%s","stamp":"%s"}\n' \
            "$tag" "$rc" "$GITREV" "$ENGINE" "$EXE_SHA" "$EXE_TS" "$STAMP" >> "$OUT/manifest.jsonl"
        return 1
    fi

    [ -f build/out_auto.bin ] && cp build/out_auto.bin "$dir/latent.bin"
    LAG="$(LATENT="$dir/latent.bin" T="$T" H="$H" W="$W" /c/AI_NVMe/pi3/venv/Scripts/python.exe - <<'PY' 2>/dev/null
import os, numpy as np
p=os.environ["LATENT"]; T=int(os.environ["T"]); H=int(os.environ["H"]); W=int(os.environ["W"])
try:
    r=np.fromfile(p,dtype=np.float32)[2:]
    a=r[:T*H*W*24].reshape(T,H,W,24)
    print("%.4f" % np.corrcoef(a[:,:,:-1,:].ravel(), a[:,:,1:,:].ravel())[0,1])
except Exception:
    print("nan")
PY
)"
    MP4="$(ls "$dir"/take*.mp4 2>/dev/null | head -1)"
    printf '{"tag":"%s","status":"ok","git":"%s","engine":"%s","engine_sha256":"%s","engine_built":"%s","geometry":{"T":%s,"H":%s,"W":%s},"prompt":"%s","seed":%s,"steps":%s,"lag1_w":%s,"video":"%s","stamp":"%s"}\n' \
        "$tag" "$GITREV" "$ENGINE" "$EXE_SHA" "$EXE_TS" "$T" "$H" "$W" \
        "$(printf '%s' "$PROMPT" | sed 's/"/\\"/g')" "$SEED" "$STEPS" "$LAG" "$MP4" "$STAMP" >> "$OUT/manifest.jsonl"
    printf '{"tag":"%s","status":"ok","git":"%s","engine":"%s","engine_sha256":"%s","engine_built":"%s","geometry":{"T":%s,"H":%s,"W":%s},"prompt":"%s","seed":%s,"steps":%s,"lag1_w":%s,"video":"%s","stamp":"%s"}\n' \
        "$tag" "$GITREV" "$ENGINE" "$EXE_SHA" "$EXE_TS" "$T" "$H" "$W" \
        "$(printf '%s' "$PROMPT" | sed 's/"/\\"/g')" "$SEED" "$STEPS" "$LAG" "$MP4" "$STAMP" > "$dir/meta.json"
    echo "$tag: ok, lag1_w=$LAG"
    return 0
}

echo "$GEOMS" | while IFS='|' read -r tag T H W ENGINE; do
    [ -z "${tag:-}" ] && continue
    run_one "$tag" "$T" "$H" "$W" "$ENGINE"
done

echo
echo "=== manifest (build/data/manifest.jsonl):"
cat "$OUT/manifest.jsonl" 2>/dev/null
