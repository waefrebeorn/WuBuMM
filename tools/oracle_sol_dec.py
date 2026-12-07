import sys, json
sys.path.insert(0, 'D:/WuBu/WuBuMM/tools')
import numpy as np, torch
from safetensors.torch import load_file
from sol_ref.template import make_template
from sol_ref.model import NonCausalViTDecoder, KEEP_24

cfg = json.load(open(r'C:/HOT/cache/h3_vae_config.json'))
vae = make_template(cfg)
m = NonCausalViTDecoder(vae, KEEP_24)
sd = load_file(r'D:/models/h3_refs/sol_h3_vae.safetensors')
r = m.load_state_dict(sd, strict=False, assign=True)
print('missing:', r.missing_keys[:8], '... total', len(r.missing_keys))
print('unexpected:', r.unexpected_keys[:8], '... total', len(r.unexpected_keys))
m.float().eval()

# normalized latent: use FCN direct latent (enc_direct64_t22) [24][7][4][4] -> (1,7,24,4,4)
z = np.fromfile(r'C:/HOT/cache/enc_direct64_t22.f32', dtype=np.float32).reshape(24, 7, 4, 4)
zt = torch.from_numpy(z).permute(1, 0, 2, 3).unsqueeze(0).float()
with torch.no_grad():
    out = m(zt)  # (1,3,F,64,64) decode_base pixels (pre-revert)
print('sol out', tuple(out.shape), 'range', float(out.min()), float(out.max()))
out.float().numpy().astype(np.float32).tofile(r'C:/HOT/cache/sol_orc_raw.f32')
# revert + clamp -> [3][F][H][W] 0..1 (our frames.f32 layout is [F,3,H,W]; save CHW)
mean = torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1, 1)
std = torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1, 1)
rgb = (out * std + mean).clamp(0, 1)[0].numpy().astype(np.float32)
rgb.tofile(r'C:/HOT/cache/sol_orc_frames.f32')
print('frames [3,F,H,W]:', rgb.shape)
# PSNR-style cos vs FCN frames (take720 frame0 region? use enc roundtrip instead: compare frame0 vs input frame crop)
src = np.fromfile(r'C:/HOT/cache/enc_test64_t22_chw.f32', dtype=np.float32).reshape(3, 22, 64, 64)
a = rgb[0].astype(np.float64).ravel(); b = src[0].astype(np.float64).ravel()
print('sol frame0 vs source frame0: cos=%.6f' % float(a @ b / np.sqrt((a @ a) * (b @ b))))
