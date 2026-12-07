@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat" x64
set VK_SDK=C:\VulkanSDK\1.4.357.0
echo Building WuBuMM H3 Vulkan Engine...
cl /O2 /std:c11 /I%VK_SDK%\Include /Isrc /Fe:build\h3vk2_text.exe src\h3vk2_text.c src\wubumm_vk_arena.c src\wubumm_vk2.c /link %VK_SDK%\Lib\vulkan-1.lib
if %ERRORLEVEL% neq 0 (
    echo BUILD FAILED
    exit /b %ERRORLEVEL%
)
echo Build successful: build\h3vk2_text.exe
