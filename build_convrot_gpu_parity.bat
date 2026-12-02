@echo off
REM build_convrot_gpu_parity.bat - gate the GPU INT8 dequant + ConvRot kernel against the CPU.
setlocal
set PATH=C:\Windows\System32;C:\Windows
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat" x64
set INCLUDE=%INCLUDE%;C:\VulkanSDK\1.4.357.0\Include;%CD%\src
set LIB=%LIB%;C:\VulkanSDK\1.4.357.0\Lib
"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Tools\MSVC\14.42.34433\bin\Hostx64\x64\cl.exe" /nologo /O2 /std:c11 /W3 /openmp /arch:AVX2 /Fe:build\convrot_gpu_parity.exe ^
   src\h3vk2_convrot_gpu_parity.c ^
   src\wubumm_vk2.c ^
   src\wubumm_convrot.c ^
   /link vulkan-1.lib /SUBSYSTEM:CONSOLE
if errorlevel 1 exit /b 1
echo BUILD OK: build\convrot_gpu_parity.exe
