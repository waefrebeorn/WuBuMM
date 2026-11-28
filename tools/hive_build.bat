@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat" x64 >nul 2>&1
if errorlevel 1 (echo VCVARS_FAILED & exit /b 1)
cl /nologo /std:c11 /W4 /Iinclude tools\hive_selftest.c src\wubu_hive.c /Fe:build\hive_selftest.exe /Fo:build\ >build\hive_selftest.log 2>&1
echo BUILD_RC=%ERRORLEVEL%
