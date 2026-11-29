@echo off
set PATH=C:\Windows\System32;C:\Windows
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat" x64
set INCLUDE=%INCLUDE%;C:\VulkanSDK\1.4.357.0\Include;C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\include
set LIB=%LIB%;C:\VulkanSDK\1.4.357.0\Lib;C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\lib\x64
"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Tools\MSVC\14.42.34433\bin\Hostx64\x64\cl.exe" /O2 /std:c11 /W0 /openmp /Fe:build\test_gemm33.exe ^
   tools\test_gemm33.c ^
   src\wubumm_vk_arena.c src\wubumm_vk2.c ^
   /I src /I src\vulkan ^
   /link vulkan-1.lib cudart.lib cublas.lib
if errorlevel 1 exit /b 1
echo BUILD OK: build\test_gemm33.exe
