@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat" x64
cl /O2 /std:c11 /I"C:\VulkanSDK\1.4.357.0\Include" /Isrc /Fe:build\h3_gemm_bench.exe tools\h3_gemm_bench.c src\h3vk2_wload.c src\wubumm_convrot.c src\wubumm_vk_arena.c src\wubumm_vk2.c src\wubumm_safetensors.c /link "C:\VulkanSDK\1.4.357.0\Lib\vulkan-1.lib" 2>&1
if %ERRORLEVEL% neq 0 (echo BUILD FAILED & exit /b %ERRORLEVEL%)
echo BUILD OK: build\h3_gemm_bench.exe
