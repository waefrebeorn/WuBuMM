@echo off
REM build_spv2h.bat - build the C11 SPIR-V header generator.
REM Kept separate from build_tiled.bat so the generator can be rebuilt without touching the engine.
set PATH=C:\Windows\System32;C:\Windows
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat" x64
if errorlevel 1 (
  echo VCVARS FAILED
  exit /b 1
)
cl /O2 /std:c11 /W3 /nologo /Fe:build\spv2h.exe tools\spv2h.c /Fo:build\spv2h.obj
if errorlevel 1 (
  echo SPV2H BUILD FAILED
  exit /b 1
)
echo SPV2H BUILD OK: build\spv2h.exe
