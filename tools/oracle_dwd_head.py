# Oracle for SolH3DWDHead (Lakonik LakonLab) on dumped DiT final features.
# Faithful transliteration of lakonlab sol_h3/model.py + sol_h3.py head.
# Input: raw f32 features [t*h*w, 5376] (DiT token grid t,h,w as args).
# Output: [F,3,H,W] f32 pixels in [0,1] (after RGBColorEncoder affine decode).
import math, struct, sys
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

DIM, HEADS, DH = 2048, 32, 64
EPS = 1e-5
WINDOW, BLOCK, T_SHIFT, TIME_NORM = 16, 5, 2, 5
PATCH_T, TRIM, OUT_CH = 4, 3, 3
ROPE_DIM = int(DH * 0.75)
NUM_LAYERS = 24

def rope(T, H, W, s, st):
    lt = ((torch.arange(T) + st) % BLOCK).float()
    ly = ((torch.arange(H) + s) % WINDOW).float()
    lx = ((torch.arange(W) + s) % WINDOW).float()
    t = (lt + 0.5) / TIME_NORM * 2 - 1
    hy = (ly + 0.5) / WINDOW * 2 - 1
    wx = (lx + 0.5) / WINDOW * 2 - 1
    grid = torch.stack(torch.meshgrid(t, hy, wx, indexing='ij'), -1).reshape(1, -1, 3)
    inv_freq = 1.0 / 100.0 ** torch.arange(0, 1, 6 / ROPE_DIM, dtype=torch.float32)
    angles = 2.0 * math.pi * grid[:, :, :, None] * inv_freq[None, None, None, :]
    angles = angles.flatten(2, 3).unsqueeze(2)
    return angles.cos(), angles.sin()

def rotate_(x, emb):
    cos, sin = emb
    half = cos.size(-1)
    first, second = x[..., :half].clone(), x[..., half:2 * half].clone()
    x[..., :half] = first * cos - second * sin
    x[..., half:2 * half] = second * cos + first * sin

def partition(x, s, st):
    B, T, H, W = x.shape[:4]
    ws, tb = WINDOW, BLOCK
    rest = x.shape[4:]
    Tp = ((T + st + tb - 1) // tb) * tb
    Hp = ((H + s + ws - 1) // ws) * ws
    Wp = ((W + s + ws - 1) // ws) * ws
    xp = x.new_zeros(B, Tp, Hp, Wp, *rest)
    xp[:, st:st + T, s:s + H, s:s + W] = x
    valid = torch.zeros(Tp, Hp, Wp, dtype=torch.bool)
    valid[st:st + T, s:s + H, s:s + W] = True
    nt, nh, nw = Tp // tb, Hp // ws, Wp // ws
    r = len(rest)
    xw = xp.view(B, nt, tb, nh, ws, nw, ws, *rest).permute(0, 1, 3, 5, 2, 4, 6, *range(7, 7 + r))
    xw = xw.reshape(B * nt * nh * nw, tb * ws * ws, *rest)
    vw = valid.view(nt, tb, nh, ws, nw, ws).permute(0, 2, 4, 1, 3, 5).reshape(nt * nh * nw, tb * ws * ws)
    return xw, vw, (B, T, H, W, Tp, Hp, Wp, nt, nh, nw)

def window_rows(B, T, H, W, nb, S, s, st):
    # padded variant (SDPA + mask), transliterated from _window_rows
    N = T * H * W
    tokens, valid, info = partition(torch.arange(1, N + 1).view(1, T, H, W), s, st)
    Tp, Hp, Wp, nt, nh, nw = info[4:]
    blocks = [(max(j * BLOCK - st, 0) // BLOCK, (min((j + 1) * BLOCK - st, T) - 1) // BLOCK) for j in range(nt)]
    global_rows = torch.tensor([[b * S + i for b in pair for i in range(S)] for pair in blocks])
    global_valid = torch.tensor([[True] * S + [b1 != b0] * S for b0, b1 in blocks])
    global_rows, global_valid = (t[:, None, None].expand(nt, nh, nw, 2 * S).reshape(-1, 2 * S) for t in (global_rows, global_valid))
    batch = torch.arange(B)[:, None, None]
    token_rows = batch * N + tokens - 1
    key_rows = torch.cat([token_rows, B * N + batch * nb * S + global_rows], -1)
    key_valid = torch.cat([valid, global_valid], -1)
    output_rows = torch.arange(token_rows.numel()).view(B, nt, nh, nw, BLOCK, WINDOW, WINDOW).permute(0, 1, 4, 2, 5, 3, 6).reshape(B, Tp, Hp, Wp)
    output_rows = output_rows[:, st:st + T, s:s + H, s:s + W].reshape(-1)
    return (token_rows.masked_fill(~valid, 0).flatten(0, 1),
            key_rows.masked_fill(~key_valid, 0).flatten(0, 1),
            key_valid.expand_as(key_rows).flatten(0, 1).contiguous(), output_rows)

def global_rows_padded(B, T, H, W, nb, S):
    N = T * H * W
    tokens = torch.arange(nb * BLOCK * H * W).view(nb, -1)
    batch = torch.arange(B)[:, None, None]
    globals_ = torch.arange(nb * S).view(nb, S)
    rows = torch.cat([batch * N + tokens, B * N + batch * nb * S + globals_], -1)
    valid = torch.cat([tokens < N, torch.ones(nb, S, dtype=torch.bool)], -1)
    return rows.masked_fill(~valid, 0).flatten(0, 1), valid.expand_as(rows).flatten(0, 1).contiguous()

def rmsnorm(x, w=None):
    v = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS)
    y = x * v
    return y if w is None else y * w

def block(x, g, sd, pfx, shifted):
    B, T, H, W, _ = x.shape
    nb, S = g.shape[1:3]
    N = B * T * H * W
    s, st = (WINDOW // 2, T_SHIFT) if shifted else (0, 0)
    both = torch.cat([x.flatten(0, 3), g.flatten(0, 2)], 0)
    qkv = F.linear(rmsnorm(both, sd[pfx + 'norm1.weight']), sd[pfx + 'attn.to_qkv.weight'], sd[pfx + 'attn.to_qkv.bias'])
    qkv = qkv.view(-1, HEADS, 3, DH)
    q = rmsnorm(qkv[:, :, 0].float())
    k = rmsnorm(qkv[:, :, 1].float())
    v = qkv[:, :, 2]
    rope_emb = rope(T, H, W, s, st)
    rotate_(q[:N].view(B, -1, HEADS, DH), rope_emb)
    rotate_(k[:N].view(B, -1, HEADS, DH), rope_emb)
    import os as _os
    if _os.environ.get('H3_ORACLE_DUMP') and not shifted and _os.environ.get('_ORACLE_QDUMPED') is None:
        _os.environ['_ORACLE_QDUMPED'] = '1'
        _p = _os.environ['H3_ORACLE_DUMP']
        q[:N].numpy().astype(np.float32).tofile(f'{_p}_l0_q.f32')
        q[N:].numpy().astype(np.float32).tofile(f'{_p}_l0_gq.f32')
        k[:N].numpy().astype(np.float32).tofile(f'{_p}_l0_k.f32')
    scale = DH ** -0.5
    # global attention (padded)
    rows, kmask = global_rows_padded(B, T, H, W, nb, S)
    og = F.scaled_dot_product_attention(
        q[N:].unflatten(0, (B * nb, S)).transpose(1, 2),
        k[rows].view(-1, rows.size(1), HEADS, DH).transpose(1, 2),
        v[rows].view(-1, rows.size(1), HEADS, DH).transpose(1, 2),
        attn_mask=kmask.view(-1, 1, 1, kmask.size(1)).expand(-1, HEADS, -1, -1) if False else (1.0 - kmask.float().view(-1, 1, 1, kmask.size(1))) * -1e30,
        scale=scale)
    og = og.transpose(1, 2).flatten(0, 1)
    # window attention (padded)
    q_rows, k_rows, key_valid, output_rows = window_rows(B, T, H, W, nb, S, s, st)
    import os as _os2
    if _os2.environ.get('H3_ORACLE_DUMP') and not shifted and _os2.environ.get('_ORACLE_WDUMPED') is None:
        _os2.environ['_ORACLE_WDUMPED'] = '1'
        _p2 = _os2.environ['H3_ORACLE_DUMP']
        qq = q[q_rows].reshape(-1, HEADS, DH); kk = k[k_rows].reshape(-1, HEADS, DH)
        print('dump shapes', tuple(qq.shape), tuple(kk.shape), flush=True)
        qq[:1280, 0].numpy().astype(np.float32).tofile(f'{_p2}_w0_qw.f32')
        kk[:1290, 0].numpy().astype(np.float32).tofile(f'{_p2}_w0_kw.f32')
        sc = (qq[:1280, 0].float() @ kk[:1290, 0].float().transpose(0, 1)) * (DH ** -0.5)
        sc.numpy().astype(np.float32).tofile(f'{_p2}_w0_sc.f32')
    o = F.scaled_dot_product_attention(
        q[q_rows].view(-1, q_rows.size(1) if q_rows.dim() > 1 else 1280, HEADS, DH).transpose(1, 2),
        k[k_rows].view(-1, k_rows.size(1) if k_rows.dim() > 1 else 1290, HEADS, DH).transpose(1, 2),
        v[k_rows].view(-1, k_rows.size(1) if k_rows.dim() > 1 else 1290, HEADS, DH).transpose(1, 2),
        attn_mask=(1.0 - key_valid.float().view(-1, 1, 1, key_valid.size(1))) * -1e30, scale=scale)
    o = o.transpose(1, 2).flatten(0, 1)[output_rows]
    import os as _os3
    if _os3.environ.get('H3_ORACLE_DUMP') and not shifted and _os3.environ.get('_ORACLE_ODUMPED') is None:
        _os3.environ['_ORACLE_ODUMPED'] = '1'
        _p3 = _os3.environ['H3_ORACLE_DUMP']
        o.numpy().astype(np.float32).tofile(f'{_p3}_l0_attnout.f32')
        v[:N].numpy().astype(np.float32).tofile(f'{_p3}_l0_v.f32')
    x = x + F.linear(o.flatten(1), sd[pfx + 'attn.to_out.weight'], sd[pfx + 'attn.to_out.bias']).view_as(x) * sd[pfx + 'scale1']
    g = g + F.linear(og.flatten(1), sd[pfx + 'attn.to_out.weight'], sd[pfx + 'attn.to_out.bias']).view_as(g) * sd[pfx + 'scale1']
    def ff(y):
        h = F.linear(rmsnorm(y.float(), sd[pfx + 'norm2.weight']), sd[pfx + 'ff.w1.weight'], sd[pfx + 'ff.w1.bias'])
        gate, up = h[..., :h.size(-1) // 2], h[..., h.size(-1) // 2:]
        return F.linear(F.silu(gate) * up, sd[pfx + 'ff.w2.weight'], sd[pfx + 'ff.w2.bias'])
    x = x + ff(x) * sd[pfx + 'scale2']
    g = g + ff(g) * sd[pfx + 'scale2']
    return x, g

def main():
    feat_path, t, h, w, out_path = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
    sd_raw = load_file('D:/models/h3_refs/dwd/pi_h3_2step_dwd_adapter.safetensors')
    sd = {k: v.float() for k, v in sd_raw.items()}
    P = 'dwd_pixel_refiner.'
    feat = torch.from_numpy(np.fromfile(feat_path, dtype=np.float32).reshape(-1, 5376))
    assert feat.shape[0] == t * h * w, (feat.shape, t, h, w)
    B = 1
    e_h, e_w = 2, 2  # src patch 32px / PATCH 16
    x = F.linear(feat, sd[P + 'feature_expand.weight'], sd[P + 'feature_expand.bias'])
    x = x.view(B, t, h, w, e_h, e_w, DIM).permute(0, 1, 2, 4, 3, 5, 6).reshape(B, t, h * e_h, w * e_w, DIM)
    T, H, W = t, h * e_h, w * e_w
    import os
    _dump = os.environ.get('H3_ORACLE_DUMP')
    if _dump: x.numpy().astype(np.float32).tofile(f'{_dump}_embed.f32')
    nb = (T + BLOCK - 1) // BLOCK
    S = 5
    g = torch.cat([sd[P + 'register_tokens'].expand(B, -1, -1), torch.zeros(B, 1, DIM)], 1)
    g = g.unsqueeze(1).expand(B, nb, -1, -1).contiguous()
    for i in range(8):
        abs_idx = NUM_LAYERS - 8 + i
        x, g = block(x, g, sd, f'{P}blocks.{i}.', shifted=(abs_idx % 2 == 1))
        print(f'block {i} (abs {abs_idx}) done, x rms {x.float().pow(2).mean().sqrt():.4f}')
        if _dump and i == 0:
            x.numpy().astype(np.float32).tofile(f'{_dump}_l0_attn.f32')
            g.numpy().astype(np.float32).tofile(f'{_dump}_l0_g.f32')
    x = F.layer_norm(x, (DIM,), sd[P + 'norm_out.weight'], sd[P + 'norm_out.bias'], EPS)
    if _dump: x.numpy().astype(np.float32).tofile(f'{_dump}_normout.f32')
    # _project_pixels per 5-latent chunk
    def proj_chunk(xc):  # (B, tchunk, H, W, D)
        Bb, tc, Hc, Wc, _ = xc.shape
        first = F.linear(xc[:, :1], sd[P + 'first_frame_proj_out.weight'], sd[P + 'first_frame_proj_out.bias'])
        first = first.view(Bb, 1, Hc, Wc, OUT_CH, PATCH_T - TRIM, 16, 16).permute(0, 1, 5, 4, 2, 6, 3, 7).reshape(Bb, 1, PATCH_T - TRIM, OUT_CH, Hc * 16, Wc * 16)
        if tc > 1:
            rest = F.linear(xc[:, 1:], sd[P + 'proj_out.weight'], sd[P + 'proj_out.bias'])
            rest = rest.view(Bb, tc - 1, Hc, Wc, OUT_CH, PATCH_T, 16, 16).permute(0, 1, 5, 4, 2, 6, 3, 7).reshape(Bb, 1, (tc - 1) * PATCH_T, OUT_CH, Hc * 16, Wc * 16)
            return torch.cat([first, rest], dim=2)
        return first
    outs = []
    for j in range(nb):
        chunk = x[:, j * BLOCK:(j + 1) * BLOCK]
        if chunk.size(1): outs.append(proj_chunk(chunk))
    out = torch.cat(outs, dim=2)  # (B,1,F,3,Hpx,Wpx)
    out = out[0, 0]  # (F,3,H,W)
    # color decode: Sol-normalized -> [-1,1] -> [0,1]
    mean = torch.tensor([-0.03, -0.088, -0.188]).view(1, 3, 1, 1)
    std = torch.tensor([0.458, 0.448, 0.45]).view(1, 3, 1, 1)
    pix = ((out * std + mean) + 1) * 0.5
    print('frames', pix.shape, 'range', float(pix.min()), float(pix.max()), 'mean', float(pix.mean()))
    np.save(out_path.replace('.f32', '_shape.npy'), np.array(pix.shape))
    pix.numpy().astype(np.float32).tofile(out_path)
    print('wrote', out_path)

if __name__ == '__main__':
    main()
