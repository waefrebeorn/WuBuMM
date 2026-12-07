import sys
sys.path.insert(0, 'C:/HOT/cache')
import numpy as np, torch
import torch.nn.functional as F
from taehv import TAEHV, MemBlock, SuperMemBlock

torch.manual_seed(0)
m = TAEHV(checkpoint_path=r'D:/models/h3_refs/taeh3.safetensors')
m.float().eval()
print('arch', m.arch_name, 'patch', m.patch_size, 'latent_ch', m.latent_channels, 't_down', m.t_downscale)

x = np.fromfile(r'C:/HOT/cache/enc_test64_t22_chw.f32', dtype=np.float32).reshape(3, 22, 64, 64)
x = torch.from_numpy(x).permute(1, 0, 2, 3).unsqueeze(0)  # N T C H W, values [0,1]
print('input', tuple(x.shape), 'range', float(x.min()), float(x.max()))

# replicate _encode_h3_video with stage dumps
def save(name, t):
    t.detach().float().numpy().astype(np.float32).tofile(rf'C:/HOT/cache/tae_orc_{name}.f32')
    print(name, tuple(t.shape), 'rms %.5f' % float(t.float().pow(2).mean().sqrt()))

batch = x.shape[0]
xx = torch.cat([x, x[:, -1:].expand(-1, -x.shape[1] % 17, -1, -1, -1)], dim=1)
xx = F.pad(xx.reshape(batch, -1, 17, *x.shape[2:]), (0, 0, 0, 0, 0, 0, 3, 0))
xx = m.preprocess_input_frames(xx)
xf = xx.flatten(0, 1)  # NT C H W (chunk-major)
save('unshuffle', xf)
# apply_model_with_memblocks parallel, with dumps; N = number of chunks-as-batch
N = xx.shape[0] * xx.shape[1]
h = xf.reshape(N * xx.shape[2], *xf.shape[2:])
nchunks = xx.shape[1]
for i, b in enumerate(m.encoder):
    if i == 4:
        # replicate the first MemBlock (encoder.4) internals with dumps, from its INPUT h
        mb = b
        NT0, C0, H0, W0 = h.shape
        T0 = NT0 // N
        hh = h.reshape(N, T0, C0, H0, W0)
        mem = F.pad(hh, (0, 0, 0, 0, 0, 0, 1, 0), value=0)[:, :T0].reshape(h.shape)
        cat = torch.cat([h, mem], 1)
        save('mb_cat', cat)
        y1 = mb.conv[1](mb.conv[0](cat)); save('mb_c0', y1)
        y2 = mb.conv[3](mb.conv[2](y1)); save('mb_c2', y2)
        y3 = mb.conv[4](y2); save('mb_c4', y3)
        h = mb.act(y3 + mb.skip(h))
        save('lvl0a_mb0', h)
        continue
    if isinstance(b, (MemBlock, SuperMemBlock)):
        NT, C, Hh, Ww = h.shape
        T = NT // N
        hh = h.reshape(N, T, C, Hh, Ww)
        mem = F.pad(hh, (0, 0, 0, 0, 0, 0, 1, 0), value=0)[:, :T].reshape(h.shape)
        h = b(h, mem)
    else:
        h = b(h)
    if i == 1: save('conv0', h)
    if i == 2: save('lvl0a_pool', h)
    if i == 3: save('lvl0a_down', h)
    if i == 4: save('lvl0a_mb0', h)
    if i == 5: save('lvl0a_mb1', h)
    if i == 6: save('lvl0', h)
    if i == 11: save('lvl1', h)
    if i == 16: save('lvl2', h)
    if i == 17: save('final', h)
lat = h.reshape(batch, -1, *h.shape[1:])[:, :-3]
save('latent', lat[0])
print('done')
