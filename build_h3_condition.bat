@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat" x64
cl /Od /Zi /std:c11 /Fo:build\wubumm_h3_condition.obj src\wubumm_h3_condition.c /link /debug /out:build\wubumm_h3_condition.exe
