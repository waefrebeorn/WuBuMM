@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat" x64
echo Building WuBuMM H3 Engine...
cl /O2 /std:c11 /Fe:build\wubumm_h3_engine.exe src\wubumm_h3_engine.c /link /out:build\wubumm_h3_engine.exe
if %ERRORLEVEL% neq 0 (
    echo BUILD FAILED
    type src\wubumm_h3_engine.c | head -5
    exit /b %ERRORLEVEL%
)
echo Build successful: build\wubumm_h3_engine.exe
