@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat" x64
set VK=C:\VulkanSDK\1.4.357.0
cd C:\Users\eman5\WuBuMM
cl /O2 /std:c11 /I%VK%\Include /Isrc /Fe:build\h3vk2_video_debug.exe h3vk2_video_debug.c src\wubumm_vk2.c /link %VK%\Lib\vulkan-1.lib 2>&1
if %ERRORLEVEL% neq 0 exit /b %ERRORLEVEL%
echo BUILD OK, running...
build\h3vk2_video_debug.exe build\h3_q8_weights 1
