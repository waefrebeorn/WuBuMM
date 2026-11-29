@echo off
REM Build Qwen3-VL Text Encoder GPU (Vulkan)
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat" x64

set VK_SDK=C:\VulkanSDK\1.4.357.0
set INCLUDES=/I src /I src/vulkan /I "%VK_SDK%\Include"
set LIBS="%VK_SDK%\Lib\vulkan-1.lib"

echo Building h3_qwen3vl_textenc_gpu.exe...
if exist build\h3_qwen3vl_textenc_gpu.exe del /f build\h3_qwen3vl_textenc_gpu.exe
cl /Od /W3 /Zi /Fe:build\h3_qwen3vl_textenc_gpu.exe ^
   h3_qwen3vl_textenc_gpu.c src\wubumm_vk_arena.c src\wubumm_vk2.c ^
   /D_CRT_SECURE_NO_WARNINGS ^
   %INCLUDES% ^
   %LIBS% ^
   /link /MACHINE:X64

if %ERRORLEVEL% NEQ 0 (
    echo BUILD FAILED!
    exit /b 1
)
echo Build OK: build\h3_qwen3vl_textenc_gpu.exe
