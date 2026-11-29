@echo off
set GCC=C:\msys64\mingw64\bin\gcc.exe
set VK=C:\VulkanSDK\1.4.357.0
echo Building H3 Vulkan Engine (MinGW)...
%GCC% -O2 -std=c11 -I%VK%\Include -Isrc -o build\h3vk2_text.exe build\h3vk2_full.c src\wubumm_vk_arena.c src\wubumm_vk2.c -L%VK%\Lib -lvulkan-1 -lpthread
if %ERRORLEVEL% neq 0 (
    echo BUILD FAILED
    exit /b %ERRORLEVEL%
)
echo Build successful: build\h3vk2_text.exe
