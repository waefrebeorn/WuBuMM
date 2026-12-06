@echo off
REM Build h3vk2_pi_i4g.exe - the int4/int8 H3 inference engine, CUDA COMPILED OUT.
REM Derived from build_h3vk2_v2.bat with the nvcc objects replaced by src\cuda_h3_stubs.c:
REM no cudart.lib, no cublas.lib, Vulkan only. Every kernel runs on the GPU through Vulkan.
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat" x64
set INCLUDE=%INCLUDE%;C:\VulkanSDK\1.4.357.0\Include
set LIB=%LIB%;C:\VulkanSDK\1.4.357.0\Lib
"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Tools\MSVC\14.42.34433\bin\Hostx64\x64\cl.exe" /O2 /std:c11 /W0 /openmp /arch:AVX2 /Fe:build\h3vk2_pi_i4g.exe ^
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
   src\h3_linear.c ^
   src\h3_text_cache.c ^
   src\wubu_hive.c ^
   src\wubu_sha256.c ^
   src\cuda_h3_stubs.c ^
   /I src /I src\vulkan /I include ^
   /link vulkan-1.lib
if errorlevel 1 exit /b 1
echo BUILD OK: build\h3vk2_pi_i4g.exe
