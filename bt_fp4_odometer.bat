@echo off
REM Reset PATH first: an over-long inherited PATH makes cmd fail with "input line is too long"
set PATH=C:\Windows\System32;C:\Windows;C:\Windows\System32\Wbem;C:\Windows\System32\WindowsPowerShell\v1.0
REM Build fp4_odometer_bench.exe - FP4 lane/endian proof + parallel decode throughput
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"

cl /O2 /W3 /std=c11 /arch:AVX2 /Fe:build\fp4_odometer_bench.exe tools\fp4_odometer_bench.c /I src
if %ERRORLEVEL% equ 0 (
    echo BUILD SUCCESS: build\fp4_odometer_bench.exe
) else (
    echo BUILD FAILED
)
