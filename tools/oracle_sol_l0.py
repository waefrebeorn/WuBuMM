import sys, json
sys.path.insert(0, 'D:/WuBu/WuBuMM/tools')
import numpy as np, torch
import torch.nn.functional as F
from safetensors.torch import load_file
from sol_ref.template import make_template, _apply_qk_norm, _apply_rotary_pos_emb_impl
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
    x = m.x_embedder(raw.permute(0, 2, 3, 4, 1).float())
    nb = (T + 4) // 5
    D = x.shape[-1]
    S = m.register_tokens.shape[1] + 1
    g = torch.cat([m.register_tokens.expand(B, -1, -1), x.new_zeros(B, 1, D)], 1)
    g = g.unsqueeze(1).expand(B, nb, S, D).contiguous()
    m._geom = (B, T, H, W, nb, S)
    blk = m.blocks[0]
    li = 0
    tb = m.block
    s, st = m._shifts(li)
    h = blk.norm1(x.float()).to(x.dtype)
    hg = blk.norm1(g.float()).to(g.dtype)
    q, k, v = blk.attn.to_qkv(h).view(B, T, H, W, m.heads, 3 * m.dh).chunk(3, -1)
    if blk.attn.norm_q is not None:
        q = _apply_qk_norm(blk.attn.norm_q, q)
        k = _apply_qk_norm(blk.attn.norm_k, k)
    cos, sin = m._rope(T, H, W, s, st, zt.device)
    q = _apply_rotary_pos_emb_impl(q.reshape(B, T * H * W, m.heads, m.dh), (cos, sin)).view(B, T, H, W, m.heads, m.dh)
    k = _apply_rotary_pos_emb_impl(k.reshape(B, T * H * W, m.heads, m.dh), (cos, sin)).view(B, T, H, W, m.heads, m.dh)
    save('l0_q', q.reshape(-1, D))
    save('l0_k', k.reshape(-1, D))
    save('l0_v', v.reshape(-1, D))
    # full layer via module for attn-out reference: rerun _layer from fresh x/g is complex; instead
    # compute window attention by calling _layer on copies and capturing o via hook-free replication:
    # simpler: run _layer and save final (already have l0_attn from stages run); here save attn o by replicating _layer attn section:
    qg, kg, vg = blk.attn.to_qkv(hg).view(B, nb, S, m.heads, 3 * m.dh).chunk(3, -1)
    if blk.attn.norm_q is not None:
        qg = _apply_qk_norm(blk.attn.norm_q, qg)
        kg = _apply_qk_norm(blk.attn.norm_k, kg)
    qw, vmask, info = m._partition(q, s, st)
    kw, _, _ = m._partition(k, s, st)
    vw, _, _ = m._partition(v, s, st)
    nt, nh, nw = info[7:]
    nW = nt * nh * nw
    tw_lo = (torch.arange(nt) * tb - st).clamp(min=0)
    tw_hi = ((torch.arange(nt) + 1) * tb - st - 1).clamp(max=T - 1)
    b0, b1 = tw_lo // tb, tw_hi // tb
    gk_idx = torch.stack([b0, b1], 1)
    gk_valid = torch.stack([torch.ones_like(b0, dtype=torch.bool), b1 != b0], 1)
    kgw = kg[:, gk_idx].reshape(B, nt, 2 * S, m.heads, m.dh)
    vgw = vg[:, gk_idx].reshape(B, nt, 2 * S, m.heads, m.dh)
    kgw = kgw[:, :, None, None].expand(B, nt, nh, nw, 2 * S, m.heads, m.dh).reshape(B * nW, 2 * S, m.heads, m.dh)
    vgw = vgw[:, :, None, None].expand(B, nt, nh, nw, 2 * S, m.heads, m.dh).reshape(B * nW, 2 * S, m.heads, m.dh)
    gmask = gk_valid[:, :, None].expand(nt, 2, S).reshape(nt, 2 * S)
    gmask = gmask[:, None, None].expand(nt, nh, nw, 2 * S).reshape(nW, 2 * S)
    Kc = torch.cat([kw, kgw], 1).transpose(1, 2)
    Vc = torch.cat([vw, vgw], 1).transpose(1, 2)
    kmask = torch.cat([vmask, gmask], 1).repeat(B, 1)[:, None, None, :]
    ow = F.scaled_dot_product_attention(qw.transpose(1, 2), Kc, Vc, attn_mask=kmask).transpose(1, 2)
    o = m._unpartition(ow, info, s, st).reshape(B, T, H, W, m.heads * m.dh)
    save('l0_attnout', o.reshape(-1, D))
    # window0/head0 intermediates (qw/Kc/Vc are (B*nW, heads|seq, ...) 4D)
    save('w0_qw', qw[0, :, 0, :])
    save('w0_kw', Kc[0, 0])
    save('w0_vw', Vc[0, 0])
    sc = (qw[0, :, 0, :] @ Kc[0, 0].T) * (m.dh ** -0.5)
    save('w0_sc', sc)
    pr = torch.softmax(sc.masked_fill(~kmask[0, 0, 0], float('-inf')), -1)
    save('w0_pr', pr)
print('done')
