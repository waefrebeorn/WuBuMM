@echo off
REM Build the single-flight HTTP endpoint (C11 + winsock + the repo's own SHA-256).
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat" x64 >nul
cd /d "%~dp0"
cl /nologo /O2 /std:c11 /I include /I src src\wubu_http_server.c src\wubu_sha256.c /Fe:build\wubu_http_server.exe /link ws2_32.lib
