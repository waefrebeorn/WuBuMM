@echo off
REM build_tools.bat - build the C11 pipeline tools (md5 selftest, spv2h, regen runner).
set PATH=C:\Windows\System32;C:\Windows
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat" x64 >nul
if errorlevel 1 ( echo VCVARS FAILED & exit /b 1 )
cl /O2 /std:c11 /W3 /nologo /I include /Fe:build\md5_selftest.exe tools\md5_selftest.c src\wubu_md5.c /Fo:build\ >nul
if errorlevel 1 ( echo MD5 SELFTEST BUILD FAILED & exit /b 1 )
cl /O2 /std:c11 /W3 /nologo /Fe:build\spv2h.exe tools\spv2h.c /Fo:build\ >nul
if errorlevel 1 ( echo SPV2H BUILD FAILED & exit /b 1 )
echo TOOLS BUILD OK
cl /O2 /std:c11 /W3 /nologo /I include /Fe:build\regen_spirv.exe tools\regen_spirv.c src\wubu_md5.c /Fo:build\ >nul
if errorlevel 1 ( echo REGEN_SPIRV BUILD FAILED & exit /b 1 )
echo REGEN_SPIRV BUILD OK
cl /O2 /std:c11 /W3 /nologo /Fe:build\spv_extract.exe tools\spv_extract.c /Fo:build\ >nul
if errorlevel 1 ( echo SPV_EXTRACT BUILD FAILED & exit /b 1 )
echo SPV_EXTRACT BUILD OK
