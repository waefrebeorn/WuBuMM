@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat" x64
"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Tools\MSVC\14.42.34433\bin\Hostx64\x64\cl.exe" /O2 /std:c11 /W0 /arch:AVX2 /I src /I"C:\VulkanSDK\1.4.357.0\Include" /Fe:build\test_coopmat_gemm.exe tools\test_coopmat_gemm.c src\wubumm_vk2.c /link /LIBPATH:"C:\VulkanSDK\1.4.357.0\Lib" vulkan-1.lib
if errorlevel 1 ( echo BUILD FAILED & exit /b 1 )
echo BUILD OK
