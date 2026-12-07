@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
cl /O2 /W3 /std=c11 /Fe:build\check_comfy_quant.exe tools\check_comfy_quant.c src\wubumm_safetensors.c /I src
