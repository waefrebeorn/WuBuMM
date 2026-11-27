@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat" x64
cl /O2 /std:c11 /openmp /Fe:build\h3_conditioning_bridge_v2.exe src\h3_conditioning_bridge_v2.c
