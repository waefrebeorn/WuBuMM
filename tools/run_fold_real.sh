#!/usr/bin/env bash
# Gate: the folded ConvRot path end to end on the GPU, against a shipped INT8 ConvRot weight matrix.
#
#   rotate activations (CPU) -> gemm_i8_rb fused dequant GEMM (GPU) -> compare to A*R(W)^T (CPU, double)
#
# exit 0 pass, 1 fail, 2 setup problem, 77 skipped because the weights are not on this machine (the checkpoint is 40 GB
# and is deliberately not in the repo, so a missing file must NOT read as a pass).
set -u
cd "$(dirname "$0")/.." || exit 2

W="${FOLD_W:-D:/models/h3/breakingdarules/minimax_h3_mt_video_vae_int8_convrot.safetensors}"
T="${FOLD_T:-decoder.transformer_blocks.0.ff.w1.weight}"
S="${FOLD_S:-decoder.transformer_blocks.0.ff.w1.weight_scale}"
EXE=build/bench_fold_real.exe
BAT=build_bench_fold_real.bat

[ -f "$W" ] || { echo "SKIP: $W not present (checkpoint not local)"; exit 77; }
[ -f "$EXE" ] || { echo "building $EXE"; cmd.exe /c "$BAT" >/tmp/fold_build.log 2>&1 || { echo "BUILD FAILED (see /tmp/fold_build.log)"; exit 2; }; }

out=$(./"$EXE" "$W" "$T" "$S" 128 8 2>&1)
rc=$?
echo "$out" | grep -E "real INT8|folded GPU path|MATCHES|DIVERGES"
[ $rc -eq 0 ] || exit 1
echo "$out" | grep -q "GPU FOLD PATH MATCHES" || exit 1
exit 0
