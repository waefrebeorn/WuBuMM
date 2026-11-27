@echo off
REM build_f16test.bat - compile and run the exhaustive f16 conversion audit (CPU only).
set PATH=C:\Windows\System32;C:\Windows
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat" x64
if errorlevel 1 exit /b 1
"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Tools\MSVC\14.42.34433\bin\Hostx64\x64\cl.exe" /nologo /std:c11 /O2 /W0 /Fe:build\test_f16_exhaustive.exe tests\test_f16_exhaustive.c
if errorlevel 1 exit /b 1
build\test_f16_exhaustive.exe
