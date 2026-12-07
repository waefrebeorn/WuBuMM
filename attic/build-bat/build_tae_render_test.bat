@echo off
REM build_tae_render_test.bat - known-answer tests for planar -> interleaved RGB (CPU only)
set PATH=C:\Windows\System32;C:\Windows
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat" x64 >nul
if errorlevel 1 exit /b 1
cl /nologo /O2 /std:c11 /Fe:build\test_tae_render.exe tests\test_tae_render.c src\tae_render.c
if errorlevel 1 exit /b 1
if errorlevel 1 exit /b 1
echo BUILD OK TAE RENDER TEST
