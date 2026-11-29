@echo off
REM build_tae_gpu_test.bat - end-to-end TAE: GPU chain vs CPU decoder
set PATH=C:\Windows\System32;C:\Windows
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat" x64 >nul
if errorlevel 1 exit /b 1
set INCLUDE=%INCLUDE%;C:\VulkanSDK\1.4.357.0\Include
set LIB=%LIB%;C:\VulkanSDK\1.4.357.0\Lib
cl /nologo /O2 /arch:AVX2 /std:c11 /DTAE_TEST_HOOKS /I src /I src\vulkan ^
   /Fe:build\test_tae_gpu_chain.exe ^
   tests\test_tae_gpu_chain.c src\tae_gpu.c src\tae_decode.c src\wubumm_vk_arena.c src\wubumm_vk2.c ^
   src\wubumm_st.c src\wubumm_nf4.c ^
   /link vulkan-1.lib
if errorlevel 1 exit /b 1
if errorlevel 1 exit /b 1
echo BUILD OK TAE GPU CHAIN
