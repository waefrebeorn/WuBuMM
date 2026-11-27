@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat" x64
cl /O2 /std:c11 /Fe:build\test_f16_debug.exe src\test_f16_debug.c
build\test_f16_debug.exe
