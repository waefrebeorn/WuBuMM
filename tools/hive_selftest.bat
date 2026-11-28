@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat" x64 >nul 2>&1
if errorlevel 1 (echo VCVARS_FAILED & exit /b 1)
cl /nologo /std:c11 /W4 /Iinclude build\hive_test2.c src\wubu_hive.c /Fe:build\hive_test2.exe /Fo:build\ >build\hive_build3.log 2>&1
echo BUILD_RC=%ERRORLEVEL%
