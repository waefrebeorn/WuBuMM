@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat" x64
set INCLUDE=%INCLUDE%;C:\VulkanSDK\1.4.357.0\Include
set LIB=%LIB%;C:\VulkanSDK\1.4.357.0\Lib
cl /O2 /std:c11 /Fe:build\test_int8_gemm.exe test_int8_gemm.c src\wubumm_vk_arena.c src\wubumm_vk2.c /I src /I src\vulkan /link vulkan-1.lib
if %ERRORLEVEL% equ 0 (
    echo BUILD SUCCESS
    build\test_int8_gemm.exe
) else (
    echo BUILD FAILED
)
