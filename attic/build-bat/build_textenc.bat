@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat" x64
cl /Od /W3 /Zi /Fe:build\wubumm_qwen3vl_textenc.exe src\wubumm_qwen3vl_textenc.c
