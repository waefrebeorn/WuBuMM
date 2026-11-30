"""Official FP32 VAE reference: convert diffusers key layout to ComfyUI's, decode OUR tile, compare.

The first attempt produced a flat image (range 0.401..0.480) because the two files name the same maths differently:
  official/diffusers : attn.to_q + to_k + to_v  (three [2048,2048] linears), attn.to_out.0, ff.net.0.proj, ff.net.2
  ComfyUI            : attn.to_qkv                ([6144,2048] fused),    attn.to_out,   ff.w1,        ff.w2
Only 77 of 303 keys overlapped, so comfy.sd.VAE silently built a randomly-initialised model. This fuses q/k/v in
q,k,v order (matching the fused layout, verified: 3*2048 == 6144) and renames the FF/out projections (shapes verified:
ff.net.0.proj [16384,2048] == ff.w1, ff.net.2 [2048,8192] == ff.w2). Keys ComfyUI needs but the official export
omits (mask_token, register_tokens) are taken from our fp16 copy -- they are not touched by decoding.
"""
import sys, types, importlib.machinery, glob, struct
import numpy as np, torch
from safetensors.torch import load_file

def mkmod(n, pkg=True):
    m = types.ModuleType(n)
    if pkg: m.__path__ = []
    m.__spec__ = importlib.machinery.ModuleSpec(n, None, is_package=pkg)
    return m
ta = mkmod('torchaudio'); fn = mkmod('torchaudio.functional', pkg=False); ta.functional = fn
sys.modules['torchaudio'] = ta; sys.modules['torchaudio.functional'] = fn
sys.path.insert(0, 'C:/AI_NVMe/pi3/ComfyUI_core')
import comfy.sd

sd = {}
for s in sorted(glob.glob('D:/wubummtmp/vae_fp32/diffusion_pytorch_model-*.safetensors')):
    sd.update(load_file(s))
print('official keys:', len(sd), 'dtypes:', {str(v.dtype) for v in sd.values()}, flush=True)

conv = {}
HEADS, HDIM = 32, 64          # verified: qkv.reshape(32,3,64,2048)[:,i] == to_q/to_k/to_v at cos 1.000000
for k, v in sd.items():
    if '.attn.to_q.' in k or '.attn.to_k.' in k or '.attn.to_v.' in k:
        continue
    nk = (k.replace('.attn.to_out.0.', '.attn.to_out.')
           .replace('.ff.net.2.', '.ff.w2.'))
    if '.ff.net.0.proj.' in k:
        # ComfyUI stores the SwiGLU projection as [up; gate], the official export as [gate; up]:
        # verified w1[:8192] == proj[8192:] and w1[8192:] == proj[:8192], both cos 1.000000.
        half = v.shape[0] // 2
        conv[nk.replace('.ff.net.0.proj.', '.ff.w1.')] = torch.cat([v[half:], v[:half]], 0)
        continue
    conv[nk] = v
blocks = sorted({k.split('.attn.')[0] for k in sd if '.attn.to_q.weight' in k})
for b in blocks:
    for part in ('weight', 'bias'):
        q = sd[f'{b}.attn.to_q.{part}']; kk = sd[f'{b}.attn.to_k.{part}']; vv = sd[f'{b}.attn.to_v.{part}']
        if part == 'weight':
            fused = torch.stack([q.reshape(HEADS, HDIM, -1), kk.reshape(HEADS, HDIM, -1), vv.reshape(HEADS, HDIM, -1)], 1).reshape(-1, q.shape[1])
        else:
            fused = torch.stack([q.reshape(HEADS, HDIM), kk.reshape(HEADS, HDIM), vv.reshape(HEADS, HDIM)], 1).reshape(-1)
        conv[f'{b}.attn.to_qkv.{part}'] = fused
print('converted keys:', len(conv), '| fused blocks:', len(blocks), flush=True)

ref_fp16 = load_file('C:/AI_NVMe/models/h3/vae/minimax_h3_video_vae_fp16.safetensors')
missing = [k for k in ref_fp16 if k not in conv]
print('filled from fp16 copy (unused by decode):', missing, flush=True)
for k in missing:
    conv[k] = ref_fp16[k]
unused = [k for k in conv if k not in ref_fp16]
print('official keys with no ComfyUI slot:', len(unused), unused[:3], flush=True)

vae = comfy.sd.VAE(sd={k: v.to(torch.float32) for k, v in conv.items()})
dec = vae.first_stage_model.decoder
print('decoder blocks:', len(dec.transformer_blocks), flush=True)

d = open('build/tile.raw', 'rb').read()
r, c = struct.unpack('<ii', d[:8])
raw = np.frombuffer(d[8:], dtype=np.float32).reshape(r, c)
mean = vae.first_stage_model.latents_mean.float().numpy()
std = vae.first_stage_model.latents_std.float().numpy()
z = ((raw - mean) / std).reshape(7, 16, 16, 24).transpose(3, 0, 1, 2)[None]
z = torch.from_numpy(np.ascontiguousarray(z)).float()
with torch.no_grad():
    y = vae.decode(z)
print('fp32 out', tuple(y.shape), 'range %.3f..%.3f mean %.3f' % (float(y.min()), float(y.max()), float(y.mean())), flush=True)
arr = y[0].float().cpu().numpy()   # ComfyUI returns [T,H,W,C]
np.ascontiguousarray(arr).tofile('build/ref_fp32_tile.f32')
print('wrote build/ref_fp32_tile.f32', arr.shape, flush=True)

ours = np.fromfile('build/tile.f32', dtype=np.float32).reshape(-1, 3, 256, 256).transpose(0, 2, 3, 1)
def cos(a, b):
    p = a.astype(np.float64).ravel(); q = b.astype(np.float64).ravel()
    return float(p @ q / np.sqrt((p * p).sum() * (q * q).sum()))
n = min(len(ours), len(arr))
dd = [cos(ours[k], arr[k]) for k in range(n)]
print('C11 vs OFFICIAL FP32: mean %.6f min %.6f (n=%d)' % (np.mean(dd), min(dd), n), flush=True)
print('  first 6:', ' '.join('%.4f' % v for v in dd[:6]), flush=True)
