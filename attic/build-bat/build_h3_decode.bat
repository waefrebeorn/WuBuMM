@echo off
REM build_h3_decode.bat - latent dump -> PPM frames via the TAE decoder (GPU or CPU)
set PATH=C:\Windows\System32;C:\Windows
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat" x64 >nul
if errorlevel 1 exit /b 1
set INCLUDE=%INCLUDE%;C:\VulkanSDK\1.4.357.0\Include
set LIB=%LIB%;C:\VulkanSDK\1.4.357.0\Lib
cl /nologo /O2 /arch:AVX2 /std:c11 /I src /I src\vulkan ^
   /Fe:build\h3_decode.exe ^
   tools\h3_decode.c src\tae_gpu.c src\tae_decode.c src\tae_render.c src\wubumm_vk_arena.c src\wubumm_vk2.c ^
   src\wubumm_st.c src\wubumm_nf4.c ^
   /link vulkan-1.lib
if errorlevel 1 exit /b 1
if errorlevel 1 exit /b 1
echo BUILD OK H3 DECODE
