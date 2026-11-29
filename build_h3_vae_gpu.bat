@echo off
REM build_h3_vae_gpu.bat — Build H3 VAE GPU decoder (CPU core + Vulkan GEMM)
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat" x64

REM Compile shared core if not exists
if not exist build\vae_core.obj (
    cl /O2 /std:c11 /openmp /c /Fobuild\vae_core.obj vae_core.c
)

cl /O2 /std:c11 /openmp /I"C:\VulkanSDK\1.4.357.0\Include" /Isrc /Fe:build\h3_vae_gpu.exe h3_vae_gpu.c src\wubumm_vk_arena.c src\wubumm_vk2.c src\wubumm_safetensors.c build\vae_core.obj /link "C:\VulkanSDK\1.4.357.0\Lib\vulkan-1.lib" 2>&1
if %ERRORLEVEL% neq 0 (
 echo BUILD FAILED
 exit /b %ERRORLEVEL%
)
if errorlevel 1 exit /b 1
echo BUILD OK: build\h3_vae_gpu.exe
echo Usage: build\h3_vae_gpu.exe ^<safetensors^> ^<latents_file^> ^<output_raw^> [num_blocks]
