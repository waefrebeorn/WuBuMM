#!/bin/bash
# Bisect oracle: does one 1-step T=7 take produce a STRUCTURED latent?
# old (11-29) binary: dxcos 0.96 ; broken (HEAD): dxcos 0.52
cd /c/Users/eman5/WuBuMM || exit 125
export MSYS2_ARG_CONV_EXCL="*"
cmd.exe /c "build_tiled.bat 7 16 28 _bis" > build/_bis_build.log 2>&1 || { echo "BUILD_FAIL"; exit 125; }
[ -f build/h3vk2_pi_tiled_bis.exe ] || { echo "NO_EXE"; exit 125; }
unset H3_ANCHOR H3_AUDIO_ROWS H3_SPEC_ROPE H3_ROUTE H3_NBLOCKS H3_SCHED H3_DUMP_STAGE H3_FORCE_DEBUG H3_X0_TRACE H3_SEED
./build/h3vk2_pi_tiled_bis.exe C:/AI_NVMe/models/h3/minimax_h3_pi2step_f16.safetensors 1 build/_bis_lat.bin > build/_bis_run.log 2>&1 || { echo "RUN_FAIL"; exit 125; }
"C:/Users/eman5/WuBuMM/.venv_wubumm/Scripts/python.exe" - <<'PY'
import numpy as np, sys
try:
    z = np.fromfile('build/_bis_lat.bin', np.float32, offset=8)
except Exception as e:
    print('READ_FAIL', e); sys.exit(125)
if z.size != 7*16*28*24:
    print('BAD_SIZE', z.size); sys.exit(125)
L = z.reshape(7,16,28,24)
def cos(a,b): return float((a*b).sum()/(np.linalg.norm(a)*np.linalg.norm(b)+1e-9))
c = float(np.mean([cos(L[0,:,i],L[0,:,i+1]) for i in range(4)]))
print('dxcos %.4f' % c)
sys.exit(0 if c > 0.80 else 1)
PY
rc=$?
echo "ORACLE_EXIT $rc"
exit $rc
