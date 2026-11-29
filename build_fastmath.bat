@echo off
REM build_fastmath.bat - fastmath table bench (exactness + throughput)
set PATH=C:\Windows\System32;C:\Windows
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat" x64
"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Tools\MSVC\14.42.34433\bin\Hostx64\x64\cl.exe" /O2 /std:c11 /W0 /arch:AVX2 /Fe:build\fastmath_bench.exe /Fo:build\ tools\fastmath_bench.c src\wubumm_fastmath.c
if errorlevel 1 ( echo BUILD FAILED & exit /b 1 )
if errorlevel 1 exit /b 1
echo BUILD OK: build\fastmath_bench.exe
