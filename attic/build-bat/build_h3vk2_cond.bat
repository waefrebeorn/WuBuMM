@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat" x64
cl /O2 /std:c11 /IC:\VulkanSDK\1.4.357.0\Include /Isrc /Fe:build\h3vk2_video_cond.exe src\h3vk2_rng.c h3vk2_video_conditioned.c src\wubumm_vk_arena.c src\wubumm_vk2.c /link C:\VulkanSDK\1.4.357.0\Lib\vulkan-1.lib 2>&1
if %ERRORLEVEL% neq 0 (
    echo BUILD FAILED
    exit /b %ERRORLEVEL%
)
echo BUILD SUCCESS: build\h3vk2_video_cond.exe
