import sys, json
sys.path.insert(0, 'D:/WuBu/WuBuMM/tools')
import numpy as np, torch
import torch.nn.functional as F
from safetensors.torch import load_file
from sol_ref.template import make_template
from sol_ref.model import NonCausalViTDecoder, KEEP_24

cfg = json.load(open(r'C:/HOT/cache/h3_vae_config.json'))
vae = make_template(cfg)
m = NonCausalViTDecoder(vae, KEEP_24)
sd = load_file(r'D:/models/h3_refs/sol_h3_vae.safetensors')
m.load_state_dict(sd, strict=False, assign=True)
m.float().eval()

def save(name, t):
    t.detach().float().numpy().astype(np.float32).tofile(rf'C:/HOT/cache/sol_orc_{name}.f32')
    print(name, tuple(t.shape))

z = np.fromfile(r'C:/HOT/cache/enc_direct64_t22.f32', dtype=np.float32).reshape(24, 7, 4, 4)
zt = torch.from_numpy(z).permute(1, 0, 2, 3).unsqueeze(0).float()

with torch.no_grad():
    B, T, _, H, W = zt.shape
    raw = zt.float() * m.latents_std.view(1, 1, -1, 1, 1) + m.latents_mean.view(1, 1, -1, 1, 1)
    raw = m.post_quant_conv(raw.transpose(1, 2))
    save('pq', raw.permute(0, 2, 3, 4, 1).reshape(-1, 24))
    x = m.x_embedder(raw.permute(0, 2, 3, 4, 1).float())  # B,T,H,W,D
    save('embed', x.reshape(-1, x.shape[-1]))
    nb = (T + 4) // 5
    D = x.shape[-1]
    S = m.register_tokens.shape[1] + 1
    g = torch.cat([m.register_tokens.expand(B, -1, -1), x.new_zeros(B, 1, D)], 1)
    g = g.unsqueeze(1).expand(B, nb, S, D).contiguous()
    m._geom = (B, T, H, W, nb, S)
    for li, blk in enumerate(m.blocks):
        x, g = m._layer(li, blk, x, g)
        if li == 0:
            save('l0_attn', x.reshape(-1, D))
            save('l0_g', g.reshape(-1, D))
    xn = m.norm_out(x)
    save('normout', xn.reshape(-1, D))
    out = m.proj_out(xn.float())
    save('proj', out.reshape(-1, out.shape[-1]))
print('done')
