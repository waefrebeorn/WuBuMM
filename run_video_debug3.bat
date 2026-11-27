@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat" x64
set VK=C:\VulkanSDK\1.4.357.0
cl /O2 /std:c11 /Isrc /IC:\VulkanSDK\1.4.357.0\Include /Fe:build\h3vk2_video_debug.exe h3vk2_video_debug.c src\wubumm_vk2.c /link C:\VulkanSDK\1.4.357.0\Lib\vulkan-1.lib
if %ERRORLEVEL% neq 0 exit /b %ERRORLEVEL%
echo Running...
build\h3vk2_video_debug.exe build\h3_q8_weights 1
