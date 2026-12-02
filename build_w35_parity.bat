@echo off
REM build_w35_parity.bat - gate the C11 W3A8/W5A8 codec against comfy-kitchen vectors.
REM Vectors: python tools/gen_w35_parity.py  (writes build\w35_ref_b{3,4,5,6}.bin)
setlocal
set PATH=C:\Windows\System32;C:\Windows
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat" x64
"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Tools\MSVC\14.42.34433\bin\Hostx64\x64\cl.exe" /nologo /O2 /std:c11 /W3 /arch:AVX2 /Fe:build\w35_parity.exe ^
   src\h3vk2_w35_parity.c ^
   src\h3vk2_w35.c ^
   src\wubumm_convrot.c ^
   /link /SUBSYSTEM:CONSOLE
if errorlevel 1 exit /b 1
echo BUILD OK: build\w35_parity.exe
