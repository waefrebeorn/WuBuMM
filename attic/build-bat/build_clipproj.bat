@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat" x64
cl /O2 /W3 /Fe:build\wubumm_clipproj_textenc.exe src\wubumm_clipproj_textenc.c
