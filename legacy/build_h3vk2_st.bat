@echo off
REM build_h3vk2_st.bat — Build H3 DiT safetensors engine
REM Compiles: h3vk2_safetensors.c + wubumm_vk2.c + wubumm_safetensors.c + h3_text_conditioning.c
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat" x64
cl /O2 /std:c11 /I"C:\VulkanSDK\1.4.357.0\Include" /Isrc /Iinclude /I"C:\VulkanSDK\1.4.357.0\Include" /Fe:build\h3vk2_safetensors.exe src\h3vk2_rng.c h3vk2_safetensors.c src\h3vk2_wload.c src\wubumm_convrot.c src\wubumm_vk_arena.c src\wubumm_vk2.c src\wubumm_safetensors.c src\h3_text_conditioning.c /link "C:\VulkanSDK\1.4.357.0\Lib\vulkan-1.lib"
if %ERRORLEVEL% neq 0 (
 echo BUILD FAILED
 exit /b %ERRORLEVEL%
)
if errorlevel 1 exit /b 1
echo BUILD OK: build\h3vk2_safetensors.exe
echo Usage: build\h3vk2_safetensors.exe ^<safetensors_path^> ^<num_steps^> ^<text_embeds_file^>
