@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat" x64
cl /O2 /std:c11 /openmp /Fe:build\h3_conditioning_bridge.exe src\h3_conditioning_bridge.c 2>&1
if %ERRORLEVEL% neq 0 (
    echo BUILD FAILED
    exit /b %ERRORLEVEL%
)
echo BUILD SUCCESS
