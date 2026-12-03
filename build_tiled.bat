@echo off
REM build_tiled.bat - h3vk2_pi with the tiled CUDA attention path linked in.
REM
REM Geometry is a build argument, not a source edit:
REM   build_tiled.bat                 -> LATENT_T=7  LATENT_H=16 LATENT_W=28  (448x256, 22 frames)
REM   build_tiled.bat 13              -> LATENT_T=13 (40 frames) same spatial
REM   build_tiled.bat 13 16 28 _t13   -> same, written to h3vk2_pi_tiled_t13.exe
REM
REM Args: %1 LATENT_T  %2 LATENT_H  %3 LATENT_W  %4 exe suffix
setlocal
set T=%1
set TH=%2
set TW=%3
set SUF=%4
if "%T%"==""  set T=7
if "%TH%"=="" set TH=16
if "%TW%"=="" set TW=28

set PATH=C:\Windows\System32;C:\Windows
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat" x64
set INCLUDE=%INCLUDE%;C:\VulkanSDK\1.4.357.0\Include
set LIB=%LIB%;C:\VulkanSDK\1.4.357.0\Lib;C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\lib\x64
"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin\nvcc.exe" -O3 -arch=sm_75 -ccbin "C:/Program Files/Microsoft Visual Studio/2022/Community/VC/Tools/MSVC/14.42.34433/bin/Hostx64/x64/cl.exe" -fmad=false -c -o build\cuda_h3_attn.obj cuda_h3_attn.cu
if errorlevel 1 exit /b 1
"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin\nvcc.exe" -O3 -arch=sm_75 -ccbin "C:/Program Files/Microsoft Visual Studio/2022/Community/VC/Tools/MSVC/14.42.34433/bin/Hostx64/x64/cl.exe" -DH3T_NO_MAIN -c -o build\cuda_h3_attn_tiled.obj cuda_h3_attn_tiled.cu
if errorlevel 1 exit /b 1
"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin\nvcc.exe" -O3 -arch=sm_75 -ccbin "C:/Program Files/Microsoft Visual Studio/2022/Community/VC/Tools/MSVC/14.42.34433/bin/Hostx64/x64/cl.exe" -c -o build\cuda_h3_attn_flash.obj cuda_h3_attn_flash.cu
if errorlevel 1 exit /b 1
echo BUILD GEOMETRY: LATENT_T=%T% LATENT_H=%TH% LATENT_W=%TW% -> %SUF%
"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Tools\MSVC\14.42.34433\bin\Hostx64\x64\cl.exe" /O2 /std:c11 /W0 /openmp /arch:AVX2 /DLATENT_T=%T% /DLATENT_H=%TH% /DLATENT_W=%TW% /Fe:build\h3vk2_pi_tiled%SUF%.exe ^
   h3vk2_safetensors_v2.c ^
   src\h3vk2_phase.c ^
   src\h3vk2_rng.c ^
   src\h3vk2_f16.c ^
   src\h3vk2_pi3.c ^
   src\h3_geom.c ^
   src\h3vk2_wload.c ^
   src\h3vk2_blockw.c ^
   src\h3vk2_ubatch.c ^
   src\wubu_hive.c ^
   src\wubumm_vk_arena.c src\wubumm_vk2.c ^
   src\wubumm_safetensors.c ^
   src\wubumm_convrot.c ^
   src\wubumm_h3_text.c ^
  src\wubu_sha256.c ^
  src\h3_text_cache.c ^
  src\h3_linear.c ^
   build\cuda_h3_attn.obj ^
   build\cuda_h3_attn_tiled.obj ^
   build\cuda_h3_attn_flash.obj ^
   /I src /I src\vulkan /I include ^
   /link vulkan-1.lib cudart.lib cublas.lib
if errorlevel 1 (
  echo BUILD FAILED
  exit /b 1
)
if errorlevel 1 exit /b 1
echo BUILD OK: build\h3vk2_pi_tiled%SUF%.exe
