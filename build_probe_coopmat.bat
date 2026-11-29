@echo off
call "C:\Program Files\Microsoft Visual Studio�2\Community\VC\Auxiliary\Buildcvarsall.bat" x64
cl /O2 /W0 /I"C:\VulkanSDK.4.357.0\Include" /Fe:build\probe_coopmat.exe tools\probe_coopmat.c /link /LIBPATH:"C:\VulkanSDK.4.357.0\Lib" vulkan-1.lib
if errorlevel 1 ( echo BUILD FAILED & exit /b 1 )
if errorlevel 1 exit /b 1
echo BUILD OK
