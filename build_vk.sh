#!/bin/bash
# build_vk.sh — VULKAN-ONLY build of the H3 engine.
#
# Same sources, same geometry switches, but:
#   * no nvcc, no .cu objects  -> CUDA leaves the link entirely
#   * no cudart.lib, no cublas.lib
#   * -DH3_VULKAN_ONLY          -> the CUDA entry points are constant macros (h3vk2_safetensors_v2.c),
#                                 and every CUDA switch is forced to its Vulkan value
#
# Why this is the default shape of the engine now: the CUDA path allocated its Q/K/V/attention
# buffers as EXPORTED (host-visible) so CUDA could map them, which put 343 MB tensors in system
# RAM and made the attention kernel read them over PCIe. That is a real cost and a real reason to
# drop the path, measured: CUDA-attention 4145.4 ms/step vs 3865.5 ms for interop-off.
#
# CORRECTION 2026-12-04: this comment used to claim the CUDA qknorm workspace caused 0xC0000409.
# It did not. ASan traced that crash to wubu_sha256_fp writing 32 hex chars + NUL into a 17-byte
# caller buffer, i.e. a 16-byte stack overrun on every fingerprint, independent of CUDA. Fixed at
# source. The CUDA removal stands on the PCIe/residency argument, not on the crash.
#
# /Zi + a PDB on every build is deliberate: tools/h3_dbg.c is a minimal C debugger that needs
# symbols to name a frame, and a build you cannot symbolize is a build you cannot debug.
#
# Args: [ignored] [ignored] [ignored] [exe_suffix]   geometry is RUNTIME (H3_LATENT_T/H/W env),
# not compile-time any more; the first three args are accepted for old callers' compatibility.
set -u
T="107"; TH="16"; TW="28"; SUF="${4:-_vk}"
MSVC="C:/Program Files/Microsoft Visual Studio/2022/Community/VC/Tools/MSVC/14.42.34433"
KITS="C:/Program Files (x86)/Windows Kits/10"; KVER="10.0.22621.0"
VK="C:/VulkanSDK/1.4.357.0"

export PATH="$MSVC/bin/Hostx64/x64:$PATH"
export INCLUDE="$MSVC/include;$KITS/Include/$KVER/ucrt;$KITS/Include/$KVER/shared;$KITS/Include/$KVER/um;$VK/Include"
export LIB="$MSVC/lib/x64;$KITS/Lib/$KVER/ucrt/x64;$KITS/Lib/$KVER/um/x64;$VK/Lib"

cd "D:/WuBu/WuBuMM" || exit 1

# The embedded *_shader.h is the build input, not the .comp: a stale header builds fine and
# computes nonsense (measured once: tile-0-only attention). Gate on it in every build.
python tools/check_shaders.py || exit 1

echo "BUILD (vulkan-only): runtime geometry via H3_LATENT_T/H/W env -> $SUF"
export MSYS2_ARG_CONV_EXCL="/*"   # without this, MSYS2 rewrites /nologo etc. to C:/msys64/... and cl sees garbage argv
CL="$MSVC/bin/Hostx64/x64/cl.exe"
"$CL" /nologo /O2 /std:c11 /W0 /openmp /arch:AVX2 /Zi \
   /DH3_VULKAN_ONLY=1 ${EXTRA_DEFS:-} \
   "/Fe:build/h3vk2_pi_tiled${SUF}.exe" "/Fdbuild/h3vk2_pi_tiled${SUF}.pdb" \
   h3vk2_safetensors_v2.c \
   src/h3vk2_phase.c src/h3vk2_rng.c src/h3vk2_f16.c src/h3vk2_pi3.c src/h3_geom.c \
   src/h3vk2_wload.c src/h3vk2_blockw.c src/h3vk2_ubatch.c src/h3vk2_i4pack.c src/wubu_hive.c \
   src/wubumm_vk_arena.c src/wubumm_vk2.c src/wubumm_safetensors.c src/wubumm_convrot.c \
   src/wubumm_h3_text.c src/wubu_sha256.c src/h3_text_cache.c src/h3_linear.c \
   src/wubu_crt_guard.c \
   src/cuda_h3_stubs.c \
   /I src /I src/vulkan /I include /I . \
   /link vulkan-1.lib
rc=$?
echo "cl rc=$rc"
ls -la "build/h3vk2_pi_tiled${SUF}.exe" 2>/dev/null | awk '{print $5, $9}'
exit $rc
