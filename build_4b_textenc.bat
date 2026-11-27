@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat" x64
cl /Od /Zi /std:c11 /Fo:build\wubumm_qwen3vl_4b_textenc.obj src\wubumm_qwen3vl_4b_textenc.c /link /debug /out:build\wubumm_qwen3vl_4b_textenc.exe
