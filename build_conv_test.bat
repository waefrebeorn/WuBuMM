@echo off
REM build_conv_test.bat - standalone Vulkan conv test (TAE decoder kernel)
set PATH=C:\Windows\System32;C:\Windows
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat" x64 >nul
if errorlevel 1 exit /b 1
set INCLUDE=%INCLUDE%;C:\VulkanSDK\1.4.357.0\Include
set LIB=%LIB%;C:\VulkanSDK\1.4.357.0\Lib
cl /nologo /O2 /arch:AVX2 /std:c11 /I src /I src\vulkan /Fe:build\test_conv2d_gpu.exe tests\test_conv2d_gpu.c src\wubumm_vk_arena.c src\wubumm_vk2.c /link vulkan-1.lib
if errorlevel 1 exit /b 1
cl /nologo /O2 /arch:AVX2 /std:c11 /I src /I src\vulkan /Fe:build\test_tae_ops_gpu.exe tests\test_tae_ops_gpu.c src\wubumm_vk2.c /link vulkan-1.lib
if errorlevel 1 exit /b 1
if errorlevel 1 exit /b 1
echo BUILD OK CONV GPU TEST
