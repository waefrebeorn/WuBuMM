@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat" x64
set INCLUDE=%INCLUDE%;C:\VulkanSDK\1.4.357.0\Include
set LIB=%LIB%;C:\VulkanSDK\1.4.357.0\Lib
cl /O2 /std:c11 /W0 /MT /Fe:build\h3vk2_staging_dit.exe ^
   h3vk2_staging_dit.c ^
   src\wubumm_vk_arena.c src\wubumm_vk2.c ^
   src\wubumm_safetensors.c ^
   /I src /I src\vulkan ^
   /link vulkan-1.lib
if errorlevel 1 exit /b 1
echo BUILD OK: build\h3vk2_staging_dit.exe
