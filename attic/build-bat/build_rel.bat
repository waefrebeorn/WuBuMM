@echo off
REM Minimal wrapper: only vcvars + one cl invocation reading an .rsp file.
REM The long inline cl command in build_tiled.bat fails with "The syntax of the command is
REM incorrect" before cl is ever invoked (verified: exe mtime never moves). A response file
REM removes cmd's parsing from the equation entirely.
setlocal
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat" x64 >nul
set INCLUDE=%INCLUDE%;C:\VulkanSDK\1.4.357.0\Include
set LIB=%LIB%;C:\VulkanSDK\1.4.357.0\Lib;C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\lib\x64
if not exist build\cuda_h3_attn.obj echo MISSING build\cuda_h3_attn.obj & exit /b 2
if not exist build\cuda_h3_attn_tiled.obj echo MISSING build\cuda_h3_attn_tiled.obj & exit /b 2
cl @build_h3_rel.rsp
if errorlevel 1 (
  echo BUILD FAILED
  exit /b 1
)
echo BUILD OK: build\h3vk2_rel.exe
