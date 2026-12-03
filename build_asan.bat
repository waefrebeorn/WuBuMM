@echo off
REM build_asan.bat - same sources as build_tiled.bat but with AddressSanitizer, to find the
REM second out-of-bounds write in the INT8 load path that value-bisection could not locate.
REM ASAN requires the dynamic CRT (/MD); the default static CRT silently disables the runtime.
set PATH=C:\Windows\System32;C:\Windows
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat" x64
set INCLUDE=%INCLUDE%;C:\VulkanSDK\1.4.357.0\Include
set LIB=%LIB%;C:\VulkanSDK\1.4.357.0\Lib;C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\lib\x64
"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Tools\MSVC\14.42.34433\bin\Hostx64\x64\cl.exe" /O1 /Zi /MD /FS /std:c11 /W0 /openmp /arch:AVX2 /fsanitize=address /Fe:build\h3vk2_asan.exe ^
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
   src\wubu_sha256.c ^
   src\wubu_hive.c ^
   src\h3_geom.c ^
   src\wubumm_h3_text.c ^
  src\h3_text_cache.c ^
  src\h3_linear.c ^
   build\cuda_h3_attn.obj ^
   build\cuda_h3_attn_tiled.obj ^
   /I src /I src\vulkan /I include ^
   /link vulkan-1.lib cudart.lib cublas.lib
if errorlevel 1 (
  echo ASAN BUILD FAILED
  exit /b 1
)
echo ASAN BUILD OK: build\h3vk2_asan.exe
