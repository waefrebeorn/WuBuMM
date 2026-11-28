@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
cl /O2 /W3 /std=c11 /openmp /arch:AVX2 /Fe:build\test_text_refine.exe tools\test_text_refine.c src\wubumm_h3_text.c src\wubumm_safetensors.c src\h3_linear.c /I src
