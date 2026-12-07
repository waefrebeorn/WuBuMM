@echo off
REM build_probe_int8_dot.bat - does this GPU accelerate 4xint8 dot products / int8 coopmat?
set PATH=C:\Windows\System32;C:\Windows
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat" x64 >nul
if errorlevel 1 exit /b 1
set INCLUDE=%INCLUDE%;C:\VulkanSDK\1.4.357.0\Include
set LIB=%LIB%;C:\VulkanSDK\1.4.357.0\Lib
cl /nologo /O2 /std:c11 /I src /I src\vulkan /Fe:build\probe_int8_dot.exe tools\probe_int8_dot.c /link vulkan-1.lib
if errorlevel 1 exit /b 1
echo BUILD OK PROBE INT8 DOT
