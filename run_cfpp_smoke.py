# CF++ 1-step realtime smoke test on 8GB Turing.
# inference.py's low_memory path swaps T5 to GPU per-encode via DynamicSwap — designed
# exactly for our rig. Run it with the repo's own 1-step config + EMA weights.
import os, subprocess, time
os.environ['HF_HOME'] = 'E:/WuBuMM/build/hf_cache'
r = subprocess.run([
    'D:/venv_cuda/Scripts/python.exe', 'inference.py',
    '--config_path', 'configs/causal_forcing_dmd_framewise_1step.yaml',
    '--checkpoint_path', 'checkpoints/causal-forcing++/framewise-1step.pt',
    '--output_folder', 'output/cfpp_1step_smoke',
    '--data_path', 'prompts/demos.txt',
    '--use_ema', '--report_timing',
], cwd='E:/engines/Causal-Forcing', capture_output=True, text=True, timeout=1800)
print('EXIT', r.returncode)
print(r.stdout[-3000:])
print('STDERR:', r.stderr[-1500:])
