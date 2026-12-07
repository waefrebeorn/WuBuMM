@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat" x64
cd C:\Users\eman5\WuBuMM
cl /O2 /TP /Fe:build\block0_ref.exe block0_ref.c 2>&1
if %ERRORLEVEL% neq 0 exit /b %ERRORLEVEL%
if errorlevel 1 exit /b 1
echo BUILD OK, running...
build\block0_ref.exe build\h3_q8_weights
