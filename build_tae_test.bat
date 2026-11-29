@echo off
set PATH=C:\Windows\System32;C:\Windows
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat" x64 >nul
if errorlevel 1 exit /b 1
cl /nologo /O2 /arch:AVX2 /std:c11 /DTAE_TEST_HOOKS /Fe:build\test_tae.exe tests\test_tae_decode.c src\tae_decode.c src\wubumm_st.c src\wubumm_nf4.c /link /SUBSYSTEM:CONSOLE
if errorlevel 1 exit /b 1
if errorlevel 1 exit /b 1
echo BUILD OK TAE TEST
