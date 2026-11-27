@echo off
REM build_st_test.bat — compile and run the parser regression test (CPU only, no GPU).
set PATH=C:\Windows\System32;C:\Windows
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat" x64
if errorlevel 1 exit /b 1
"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Tools\MSVC\14.42.34433\bin\Hostx64\x64\cl.exe" /nologo /std:c11 /O2 /W0 /I. /Fe:build\test_st_dtype.exe tests\test_st_dtype.c src\wubumm_st.c src\wubumm_nf4.c
if errorlevel 1 exit /b 1
build\test_st_dtype.exe %1
