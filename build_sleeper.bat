@echo off
setlocal
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat" x64 >nul 2>&1
cd /d "%~dp0"
where cl >nul 2>&1
if errorlevel 1 (
  echo SLEEPER BUILD: cl not found on PATH
  exit /b 1
)
cl /nologo /O2 /Fe:build\sleeper.exe tools\sleeper.c
if errorlevel 1 exit /b 1
echo SLEEPER OK
