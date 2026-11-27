@echo off
REM Compile vae_core.c to object file for sharing between CPU and GPU VAE
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat" x64
cl /O2 /std:c11 /openmp /c /Fobuild\vae_core.obj vae_core.c
echo DONE: build\vae_core.obj
