@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat" x64
set VK=C:\VulkanSDK\1.4.357.0
cd C:\Users\eman5\WuBuMM
cl /O2 /std:c11 /I%VK%\Include /Isrc /Fe:build\test_gemm_real.exe test_gemm_real.c src\wubumm_vk_arena.c src\wubumm_vk2.c /link %VK%\Lib\vulkan-1.lib 2>&1
if %ERRORLEVEL% neq 0 exit /b %ERRORLEVEL%
if errorlevel 1 exit /b 1
echo BUILD OK, running...
build\test_gemm_real.exe
