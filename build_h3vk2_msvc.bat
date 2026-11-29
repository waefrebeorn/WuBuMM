@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat" x64
set VK=C:\VulkanSDK\1.4.357.0
echo Building H3 Vulkan Engine (MSVC)...
cl /O2 /std:c11 /I%VK%\Include /Isrc /Fe:build\h3vk2_text.exe build\h3vk2_full.c src\wubumm_vk_arena.c src\wubumm_vk2.c /link %VK%\Lib\vulkan-1.lib 2>&1
if %ERRORLEVEL% neq 0 (
    echo BUILD FAILED
    exit /b %ERRORLEVEL%
)
echo Build successful: build\h3vk2_text.exe
