@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
cl /O2 /W3 /std=c11 /Fe:build\h3_vae_frames_c11.exe tools\h3_vae_frames_c11.c src\wubumm_vae_temporal.c /I src
