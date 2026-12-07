@echo off
setlocal
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" 2>nul
if errorlevel 1 (
  call "C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat" 2>nul
)
if errorlevel 1 (
  call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" 2>nul
)

set VULKAN_SDK=C:\VulkanSDK\1.4.357.0
set INCLUDES=/I src /I src/vulkan /I %VULKAN_SDK%\Include /I %LOCALAPPDATA%\hermes\include
set LIBS=%VULKAN_SDK%\Lib\vulkan-1.lib /LIBPATH:%VULKAN_SDK%\Lib

cl /Od /W0 /nologo test_dispatch_main.c src/wubumm_vk2.c /Fe:build\test_dispatch.exe %INCLUDES% %LIBS% /link /MACHINE:X64 2>&1
