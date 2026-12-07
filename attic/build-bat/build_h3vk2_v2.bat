@echo off
set PATH=C:\Windows\System32;C:\Windows
REM Build h3vk2_safetensors_v2.exe - corrected DiT loop order
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat" x64
set INCLUDE=%INCLUDE%;C:\VulkanSDK\1.4.357.0\Include
set LIB=%LIB%;C:\VulkanSDK\1.4.357.0\Lib;C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\lib\x64
"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin\nvcc.exe" -O3 -arch=sm_75 -ccbin "C:/Program Files/Microsoft Visual Studio/2022/Community/VC/Tools/MSVC/14.42.34433/bin/Hostx64/x64/cl.exe" -fmad=false -c -o build\cuda_h3_attn.obj cuda_h3_attn.cu
if errorlevel 1 exit /b 1
"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin\nvcc.exe" -O3 -arch=sm_75 -ccbin "C:/Program Files/Microsoft Visual Studio/2022/Community/VC/Tools/MSVC/14.42.34433/bin/Hostx64/x64/cl.exe" -fmad=false -DH3T_NO_MAIN -c -o build\cuda_h3_attn_tiled.obj cuda_h3_attn_tiled.cu
if errorlevel 1 exit /b 1
"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Tools\MSVC\14.42.34433\bin\Hostx64\x64\cl.exe" /O2 /std:c11 /W0 /openmp /Fe:build\h3vk2_safetensors_v2.exe ^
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
   build\cuda_h3_attn.obj ^
   build\cuda_h3_attn_tiled.obj ^
   /I src /I src\vulkan /I include ^
   /link vulkan-1.lib cudart.lib cublas.lib
if errorlevel 1 exit /b 1
echo BUILD OK: build\h3vk2_safetensors_v2.exe
