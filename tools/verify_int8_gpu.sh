#!/bin/bash
# verify_int8_gpu.sh — after the staging-drain fix: is the INT8 GPU dequant path honest?
set -u
cd /c/Users/eman5/WuBuMM || exit 1
export MSYS2_ARG_CONV_EXCL="*"
cmd.exe /c "build_tiled.bat 7 16 28 _fixup" > build/_build_fixup.log 2>&1 || { echo "BUILD FAILED"; grep -E "error C" build/_build_fixup.log | head -5; exit 1; }
grep -q "BUILD OK" build/_build_fixup.log || { echo "no BUILD OK"; exit 1; }

echo "=== 1. fill audit (SRCAUDIT/FILLAUDIT) ==="
H3_CONVROT_TRACE=1 H3_NO_DEBUG=1 H3_NBLOCKS=1 ./build/h3vk2_pi_tiled_fixup.exe \
  C:/AI_NVMe/models/h3/minimax_h3_pi2step_i8.safetensors 1 build/_fxa.bin > build/_fxa.log 2>&1
grep -E "SRCAUDIT|FILLAUDIT" build/_fxa.log | cut -c1-150

echo "=== 2. full 50-block step, GPU dequant rot=0 ==="
H3_CONVROT_TRACE=1 ./build/h3vk2_pi_tiled_fixup.exe \
  C:/AI_NVMe/models/h3/minimax_h3_pi2step_i8.safetensors 1 build/_fx_gpu.bin > build/_fx_gpu.log 2>&1
echo "exit=$?"
grep -m1 "VELOCITY_CHECK" build/_fx_gpu.log
grep -m1 "XSTAT" build/_fx_gpu.log
grep -m1 "After out_proj" build/_fx_gpu.log

echo "=== 3. compare ==="
"C:/Users/eman5/WuBuMM/.venv_wubumm/Scripts/python.exe" - <<'PY'
import numpy as np
def load(p): return np.fromfile(p, np.float32, offset=8).reshape(7,16,28,24)
def c(x,y): return float((x*y).sum()/np.sqrt((x*x).sum()*(y*y).sum()))
def dxcos(a):
    v=a[0][:,:4,:]; out=[]
    for i in range(3):
        x=v[i].ravel(); y=v[i+1].ravel()
        out.append(float((x*y).sum()/np.sqrt((x*x).sum()*(y*y).sum())))
    return float(np.mean(out))
ref=load('build/_abx_before.bin'); cpu=load('build/_tw_cpu.bin'); g=load('build/_fx_gpu.bin')
print('gpu vs cpu        cos %.6f  maxdiff %.5f'%(c(g,cpu), np.abs(g-cpu).max()))
print('gpu vs f16 ref    cos %.6f   cpu vs f16 ref cos %.6f'%(c(g,ref), c(cpu,ref)))
print('dxcos gpu %.4f   cpu %.4f   ref %.4f   rms gpu %.3f'%(dxcos(g), dxcos(cpu), dxcos(ref), np.sqrt((g*g).mean())))
PY
