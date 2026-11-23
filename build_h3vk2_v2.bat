@echo off
REM Build h3vk2_safetensors_v2.exe - corrected DiT loop order
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat" x64
set INCLUDE=%INCLUDE%;C:\VulkanSDK\1.4.357.0\Include
set LIB=%LIB%;C:\VulkanSDK\1.4.357.0\Lib;C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\lib\x64
"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin\nvcc.exe" -O3 -arch=sm_75 -c -o build\cuda_h3_attn.obj cuda_h3_attn.cu
if errorlevel 1 exit /b 1
cl /O2 /std:c11 /W0 /Fe:build\h3vk2_safetensors_v2.exe ^
   h3vk2_safetensors_v2.c ^
   src\wubumm_vk2.c ^
   src\wubumm_safetensors.c ^
   build\cuda_h3_attn.obj ^
   /I src /I src\vulkan ^
   /link vulkan-1.lib cudart.lib cublas.lib
echo BUILD OK: build\h3vk2_safetensors_v2.exe
