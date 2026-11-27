@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat" x64
set INCLUDE=%INCLUDE%;C:\VulkanSDK\1.4.357.0\Include
set LIB=%LIB%;C:\VulkanSDK\1.4.357.0\Lib
cl /I. /Isrc test_gemm2.c src/wubumm_vk2.c /Fe:build/test_gemm2.exe user32.lib gdi32.lib vulkan-1.lib
