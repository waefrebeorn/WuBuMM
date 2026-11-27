@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat" x64
cl /I. /Isrc tools/check_patch_weight.c src/wubumm_safetensors.c /Fe:build/check_patch_weight.exe
