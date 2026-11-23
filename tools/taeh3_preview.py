#!/usr/bin/env python3
"""Fast TAEH3 preview of a WuBuMM H3 latent bin [T*H*W, 24] f32 with 2-int header.

Usage: python tools/taeh3_preview.py build/h3_dit_revert50.bin out.png
"""
import sys
import time
import numpy as np
import torch

sys.path.insert(0, r"E:\engines\sana-sol\models\minimax_h3\super_acceleration\vendor\taeh3")
from taehv import TAEHV

LAT = sys.argv[1]
OUT = sys.argv[2] if len(sys.argv) > 2 else "taeh3_preview.png"
CKPT = r"C:\AI_NVMe\models\taeh3.safetensors"

with open(LAT, "rb") as f:
    a, b = np.frombuffer(f.read(8), dtype=np.int32)
    rows = np.frombuffer(f.read(), dtype=np.float32)
assert a == 7 * 16 * 28 and b == 24, (a, b)
MEAN = np.array([0.858090341091156, -0.9606591463088989, 1.0661640167236328, -0.5090325474739075, -0.2727581858634949, -1.3675414323806763, -0.2553254961967468, -0.26907554268836975, -0.5376840829849243, -0.0464097298681736, 0.6657370328903198, 0.19690127670764923, -0.5460608005523682, -0.4035342037677765, -0.23683024942874908, 0.25928452610969543, -0.30133944749832153, 0.211341992020607, -1.1206848621368408, 0.3581933379173279, -0.04225143790245056, 0.2604829967021942, 0.22864092886447906, 0.7056031823158264], dtype=np.float32)
STD = np.array([1.2223774194717407, 1.2767263650894165, 1.68317747116088865, 1.7549455165863037, 1.5636216402053833, 2.194143533706665, 0.9653137922286987, 1.0569885969161987, 0.841948926448822, 0.7729952931404114, 1.8955937623977661, 0.946841835975647, 0.7996809482574463, 0.44988900423049927, 0.7197399735450745, 0.6936293244361877, 2.961095094680786, 2.7694199085235596, 3.0496184825897217, 2.1088054180145265, 3.276226282119751, 3.1627357006073, 2.2816812992095947, 2.6127843856811525], dtype=np.float32)
lat = ((rows.reshape(7, 16, 28, 24) - MEAN) / STD).transpose(0, 3, 1, 2)[None].astype(np.float16)
from safetensors.torch import load_file
import torch as _torch
sd = load_file(CKPT)
_orig_load = _torch.load
_torch.load = lambda *a, **k: sd
try:
    tae = TAEHV(checkpoint_path="taeh3.safetensors").cuda().half().eval()
finally:
    _torch.load = _orig_load
t0 = time.time()
with torch.no_grad():
    frames = tae.decode_video(torch.from_numpy(lat).cuda(), parallel=True)
torch.cuda.synchronize()
print(f"TAEH3 decode {frames.shape} in {time.time()-t0:.2f}s")
img = frames[0, 0].float().clamp(0, 1).mul(255).to(torch.uint8).cpu().numpy()
from PIL import Image
Image.fromarray(img.transpose(1, 2, 0)).save(OUT)
print("saved", OUT)
