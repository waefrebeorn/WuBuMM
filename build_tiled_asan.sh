#!/bin/bash
# build_tiled.sh — bash port of build_tiled.bat (cmd //c is unreliable on this box).
# Args: [LATENT_T] [LATENT_H] [LATENT_W] [exe_suffix]
set -u
T="${1:-107}"; TH="${2:-16}"; TW="${3:-28}"; SUF="${4:-}"
MSVC="C:/Program Files/Microsoft Visual Studio/2022/Community/VC/Tools/MSVC/14.42.34433"
KITS="C:/Program Files (x86)/Windows Kits/10"; KVER="10.0.22621.0"
VK="C:/VulkanSDK/1.4.357.0"
CUDA="C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.4"

export PATH="$MSVC/bin/Hostx64/x64:$CUDA/bin:$PATH"
export INCLUDE="$MSVC/include;$KITS/Include/$KVER/ucrt;$KITS/Include/$KVER/shared;$KITS/Include/$KVER/um;$VK/Include"
export LIB="$MSVC/lib/x64;$KITS/Lib/$KVER/ucrt/x64;$KITS/Lib/$KVER/um/x64;$VK/Lib;$CUDA/lib/x64"

cd "D:/WuBu/WuBuMM" || exit 1
CCBIN="$MSVC/bin/Hostx64/x64"

# Shader header gate. The embedded *_shader.h is the build input, not the .comp, so a shader edit
# that never got recompiled produces a binary that runs code no longer in the tree -- silently:
# everything builds, kernels launch, results are merely wrong. Measured once already: a stale
# flash_attn_cm2 header returned tile-0-only attention (cos 1.000000 at T=16, 0.126 at T=2048).
# Deliberate override for archaeology: H3_ALLOW_STALE_SHADERS=1 bash build_tiled.sh ...
python tools/check_shaders.py || exit 1

nvcc -O3 -arch=sm_75 -ccbin "$CCBIN" -fmad=false -c -o build/cuda_h3_attn.obj cuda_h3_attn.cu || exit 1
nvcc -O3 -arch=sm_75 -ccbin "$CCBIN" -DH3T_NO_MAIN -c -o build/cuda_h3_attn_tiled.obj cuda_h3_attn_tiled.cu || exit 1
nvcc -O3 -arch=sm_75 -ccbin "$CCBIN" -c -o build/cuda_h3_attn_flash.obj cuda_h3_attn_flash.cu || exit 1
nvcc -O3 -arch=sm_75 -ccbin "$CCBIN" -c -o build/cuda_h3_attn_flash_bn16.obj cuda_h3_attn_flash_bn16.cu || exit 1

echo "BUILD GEOMETRY: LATENT_T=$T LATENT_H=$TH LATENT_W=$TW -> $SUF"
CL="$MSVC/bin/Hostx64/x64/cl.exe"
"$CL" /nologo /O1 /Zi /fsanitize=address /std:c11 /W0 /openmp /arch:AVX2 /DLATENT_T="$T" /DLATENT_H="$TH" /DLATENT_W="$TW" ${EXTRA_DEFS:-} \
   "/Fe:build/h3vk2_pi_tiled${SUF}.exe" \
   h3vk2_safetensors_v2.c \
   src/h3vk2_phase.c src/h3vk2_rng.c src/h3vk2_f16.c src/h3vk2_pi3.c src/h3_geom.c \
   src/h3vk2_wload.c src/h3vk2_blockw.c src/h3vk2_ubatch.c src/wubu_hive.c \
   src/wubumm_vk_arena.c src/wubumm_vk2.c src/wubumm_safetensors.c src/wubumm_convrot.c \
   src/wubumm_h3_text.c src/wubu_sha256.c src/h3_text_cache.c src/h3_linear.c \
   src/wubu_crt_guard.c src/h3vk2_i4pack.c \
   build/cuda_h3_attn.obj build/cuda_h3_attn_tiled.obj build/cuda_h3_attn_flash.obj \
   build/cuda_h3_attn_flash_bn16.obj \
   /I src /I src/vulkan /I include \
   /link vulkan-1.lib cudart.lib cublas.lib
rc=$?
echo "cl rc=$rc"
ls -la "build/h3vk2_pi_tiled${SUF}.exe" 2>/dev/null | awk '{print $5, $9}'
exit $rc
