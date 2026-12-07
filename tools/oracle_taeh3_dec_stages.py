import sys
sys.path.insert(0, 'C:/HOT/cache')
import numpy as np, torch
import torch.nn.functional as F
from taehv import TAEHV, MemBlock, SuperMemBlock

m = TAEHV(checkpoint_path=r'D:/models/h3_refs/taeh3.safetensors')
m.float().eval()

def save(name, t):
    t.detach().float().numpy().astype(np.float32).tofile(rf'C:/HOT/cache/tae_orc_dec_{name}.f32')
    print(name, tuple(t.shape), 'rms %.4f' % float(t.detach().float().pow(2).mean().sqrt()))

z = np.fromfile(r'C:/HOT/cache/tae64_t22.f32', dtype=np.float32).reshape(24, 7, 4, 4)
zt = torch.from_numpy(z).permute(1, 0, 2, 3).unsqueeze(0)  # N T C H W

# replicate _decode_h3_video with dumps (parallel memblock apply, N=1)
with torch.no_grad():
    h = zt.reshape(zt.shape[0] * zt.shape[1], *zt.shape[2:])
    N = zt.shape[0]
    Ttot = zt.shape[1]
    for i, b in enumerate(m.decoder):
        if isinstance(b, (MemBlock, SuperMemBlock)):
            NT, C, Hh, Ww = h.shape
            T = NT // N
            hh = h.reshape(N, T, C, Hh, Ww)
            mem = F.pad(hh, (0, 0, 0, 0, 0, 0, 1, 0), value=0)[:, :T].reshape(h.shape)
            h = b(h, mem)
        else:
            h = b(h)
        if i == 2: save('conv1', h)
        if i == 5: save('lvl0_mb', h)
        if i == 6: save('lvl0_up', h)
        if i == 8: save('lvl0_tg', h)
        if i == 11: save('lvl1_mb', h)
        if i == 12: save('lvl1_up', h)
        if i == 14: save('lvl1_tg', h)
        if i == 17: save('lvl2_mb', h)
        if i == 18: save('lvl2_up', h)
        if i == 20: save('lvl2_tg', h)
        if i == 21: save('pre22', h)
        if i == 22: save('final22', h)
print('done')
