@echo off
cd /d D:\WuBu\WuBuMM
set H3_TIMING=1
set H3_SCHED=pi15
build\h3vk2_pi_tiled_vk.exe C:/HOT/models/h3/minimax_h3_pi2step_1_5_i8_v2.safetensors 1 > build\vkonly3.log 2>&1
echo EXIT=%ERRORLEVEL%
