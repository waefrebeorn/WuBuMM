#!/bin/bash
# verify_sha_fix.sh — rebuild ASan + release Vulkan-only after the wubu_sha256_fp bound fix.
set -u
cd /d/WuBu/WuBuMM || exit 1
MSVC="C:/Program Files/Microsoft Visual Studio/2022/Community/VC/Tools/MSVC/14.42.34433"
KITS="C:/Program Files (x86)/Windows Kits/10"; KVER="10.0.22621.0"; VK="C:/VulkanSDK/1.4.357.0"
export PATH="$MSVC/bin/Hostx64/x64:$PATH"
export INCLUDE="$MSVC/include;$KITS/Include/$KVER/ucrt;$KITS/Include/$KVER/shared;$KITS/Include/$KVER/um;$VK/Include"
export LIB="$MSVC/lib/x64;$KITS/Lib/$KVER/ucrt/x64;$KITS/Lib/$KVER/um/x64;$VK/Lib"
CL="$MSVC/bin/Hostx64/x64/cl.exe"
SRC="h3vk2_safetensors_v2.c src/h3vk2_phase.c src/h3vk2_rng.c src/h3vk2_f16.c src/h3vk2_pi3.c src/h3_geom.c src/h3vk2_wload.c src/h3vk2_blockw.c src/h3vk2_ubatch.c src/wubu_hive.c src/wubumm_vk_arena.c src/wubumm_vk2.c src/wubumm_safetensors.c src/wubumm_convrot.c src/wubumm_h3_text.c src/wubu_sha256.c src/h3_text_cache.c src/h3_linear.c src/cuda_h3_stubs.c"

echo "=== [1/4] ASan rebuild ==="
"$CL" /nologo /Od /Zi /MDd /std:c11 /W0 /arch:AVX2 /fsanitize=address \
  /DLATENT_T=107 /DLATENT_H=16 /DLATENT_W=28 /DH3_VULKAN_ONLY=1 \
  "/Fe:build/h3vk2_asan.exe" /Fdbuild/h3vk2_asan.pdb $SRC \
  /I src /I src/vulkan /I include /I . /link vulkan-1.lib > build/build_asan3.log 2>&1
echo "asan build rc=$?"

echo "=== [2/4] ASan run ==="
export H3_TIMING=1 H3_SCHED=pi15
./build/h3vk2_asan.exe C:/HOT/models/h3/minimax_h3_pi2step_1_5_i8_v2.safetensors 1 > build/asan_run5.log 2>&1
echo "asan run rc=$?"
echo "asan errors: $(grep -ac 'ERROR: AddressSanitizer' build/asan_run5.log)"
grep -a "PROV noise" build/asan_run5.log | head -1 | tr -d '\r'
grep -a "EULER step" build/asan_run5.log | tail -1 | tr -d '\r'

echo "=== [3/4] release Vulkan-only rebuild ==="
bash build_vk.sh 107 16 28 _vk > build/build_vk4.log 2>&1
echo "vk build rc=$?"; grep -a "cl rc=" build/build_vk4.log | tr -d '\r'

echo "=== [4/4] release Vulkan-only run ==="
./build/h3vk2_pi_tiled_vk.exe C:/HOT/models/h3/minimax_h3_pi2step_1_5_i8_v2.safetensors 1 > build/vkonly4.log 2>&1
rc=$?
echo "vk run rc=$rc blocks=$(grep -ac 'TIMING block' build/vkonly4.log)"
grep -a "PROV noise" build/vkonly4.log | head -1 | tr -d '\r'
grep -a "attn call" build/vkonly4.log | head -2 | tr -d '\r'
grep -a "EULER step" build/vkonly4.log | tail -1 | tr -d '\r'
grep -a "TIMING block" build/vkonly4.log | sed 's/.*compute=\([0-9.]*\).*/\1/' | sort -n | awk '{a[NR]=$1} END{print "block median="a[int(NR/2)]" max="a[NR]}'
echo DONE_VERIFY
