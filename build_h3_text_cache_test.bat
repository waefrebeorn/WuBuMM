@echo off
REM build_h3_text_cache_test.bat - strict-key tests for the token-refiner cache (CPU only)
set PATH=C:\Windows\System32;C:\Windows
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat" x64 >nul
if errorlevel 1 exit /b 1
cl /nologo /O2 /std:c11 /I src /Fe:build\test_h3_text_cache.exe tests\test_h3_text_cache.c src\h3_text_cache.c
if errorlevel 1 exit /b 1
if errorlevel 1 exit /b 1
echo BUILD OK TEXT CACHE TEST
