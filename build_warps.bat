@echo off
REM build_warps.bat <N> - rebuild the tiled-attention kernel with H3T_WARPS=N and link an exe
REM named h3vk2_w<N>.exe. H3T_WARPS is query rows per block: raising it divides the number of
REM blocks (and therefore the number of times every K/V tile is re-read) but grows the shared
REM footprint: Qs[N][128] + Ps[N][32] + Ks/Vs[32][132] floats.
set N=%1
set PATH=C:\Windows\System32;C:\Windows
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat" x64
set INCLUDE=%INCLUDE%;C:\VulkanSDK\1.4.357.0\Include
set LIB=%LIB%;C:\VulkanSDK\1.4.357.0\Lib;C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\lib\x64
"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin\nvcc.exe" -O3 -arch=sm_75 -DH3T_NO_MAIN -DH3T_WARPS=%N% -ccbin "C:/Program Files/Microsoft Visual Studio/2022/Community/VC/Tools/MSVC/14.42.34433/bin/Hostx64/x64/cl.exe" -c -o build\cuda_h3_attn_tiled_w%N%.obj cuda_h3_attn_tiled.cu
if errorlevel 1 exit /b 1
"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin\nvcc.exe" -O3 -arch=sm_75 -ccbin "C:/Program Files/Microsoft Visual Studio/2022/Community/VC/Tools/MSVC/14.42.34433/bin/Hostx64/x64/cl.exe" -fmad=false -c -o build\cuda_h3_attn.obj cuda_h3_attn.cu
if errorlevel 1 exit /b 1
"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Tools\MSVC\14.42.34433\bin\Hostx64\x64\cl.exe" /O2 /std:c11 /W0 /openmp /arch:AVX2 /Fe:build\h3vk2_w%N%.exe ^
   h3vk2_safetensors_v2.c ^
   src\h3vk2_phase.c ^
   src\h3vk2_rng.c ^
   src\h3vk2_f16.c ^
   src\h3vk2_pi3.c ^
   src\h3vk2_wload.c ^
   src\h3vk2_blockw.c ^
   src\h3vk2_ubatch.c ^
   src\wubumm_vk_arena.c src\wubumm_vk2.c ^
   src\wubumm_safetensors.c ^
   src\wubumm_convrot.c ^
   src\wubumm_h3_text.c ^
  src\h3_text_cache.c ^
  src\h3_linear.c ^
   build\cuda_h3_attn.obj ^
   build\cuda_h3_attn_tiled_w%N%.obj ^
   /I src /I src\vulkan ^
   /link vulkan-1.lib cudart.lib cublas.lib
if errorlevel 1 (
  echo WARPS BUILD FAILED
  exit /b 1
)
echo WARPS BUILD OK: h3vk2_w%N%.exe
