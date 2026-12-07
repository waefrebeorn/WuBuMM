@echo off
REM Build the C-side block parity comparator with MSVC (no gcc on this rig).
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat" x64 >nul
cd /d "%~dp0"
cl /nologo /O2 /std:c11 /arch:AVX2 /I src tools\h3_c_block.c src\wubumm_h3block.c src\wubumm_matmul.c src\wubumm_rmsnorm.c src\wubumm_folded.c src\wubumm_nf4.c /Fe:build\h3_c_block.exe /link /LIBPATH:"C:\VulkanSDK\1.4.357.0\Lib"
