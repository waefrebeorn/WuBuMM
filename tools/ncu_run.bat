@echo off
REM ncu_run.bat - wrapper so the Nsight Compute path with spaces is not re-quoted by the shell.
REM Profiles one Vulkan conv dispatch (test_conv2d_gpu.exe --profile).
set NCU=C:\Program Files\NVIDIA Corporation\Nsight Compute 2024.1.1\ncu.bat
if not exist "%NCU%" (
    echo NCU NOT FOUND: %NCU%
    exit /b 2
)
"%NCU%" --launch-count 1 ^
  --metrics gpu__time_duration.sum,sm__throughput.avg.pct_of_peak_sustained_elapsed,l1tex__throughput.avg.pct_of_peak_sustained_elapsed,lts__throughput.avg.pct_of_peak_sustained_elapsed,sm__warps_active.avg.pct_of_peak_sustained_active,launch__registers_per_thread,launch__occupancy_limit_shared_mem,launch__occupancy_limit_registers ^
  .\build\test_conv2d_gpu.exe --profile
exit /b %ERRORLEVEL%
