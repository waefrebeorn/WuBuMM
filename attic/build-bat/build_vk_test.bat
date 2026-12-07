@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat" x64
set VK=C:\VulkanSDK\1.4.357.0
echo Building Vulkan test...
cl /O2 /std:c11 /I%VK%\Include /Fe:build\vk_test.exe src\vk_test.c /link %VK%\Lib\vulkan-1.lib
if %ERRORLEVEL% neq 0 (
    echo BUILD FAILED
    exit /b %ERRORLEVEL%
)
echo Build successful: build\vk_test.exe
