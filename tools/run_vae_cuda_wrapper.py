import subprocess, sys, os
env = os.environ.copy()
env['PYTHONPATH'] = ''
env['PYTHONHOME'] = ''
result = subprocess.run(
    [r'D:\code\Wan2GP\.venv_win\Scripts\python.exe', r'C:\Users\eman5\WuBuMM\tools\vae_cuda.py',
     r'D:\code\Wan2GP\ckpts\MiniMax-H3-video_vae_fp16.safetensors',
     r'C:\Users\eman5\WuBuMM\build\h3_vae_input_from_cfg3.bin',
     r'C:\Users\eman5\WuBuMM\build\h3_vae_cuda_output.bin'],
    env=env, capture_output=True, text=True
)
print(result.stdout)
print(result.stderr)
