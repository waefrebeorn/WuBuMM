"""PyTorch reference forward for the MiniMax Music3 flow-matching transformer.

Loads the EXACT same F32 .bin weights the C11 engine uses (D:/WuBuMM_build/transformer_weights),
runs the block math in float32, and exposes block outputs for cosine-similarity comparison.

Block math (verified against MiniMax-AI/MiniMax-Music3 + ComfyUI dit_fp16):
  - time embedding: temb = time_w2 @ silu(time_w1 @ fourier(t)) + time_b2
  - temb prepended as TOKEN 0 (NOT AdaLN) -> seq len = L+1
  - per block: x = x + attn(layernorm(x)); x = x + ff(layernorm(x))
  - layernorm: standard (mean/std over d, *weight + bias)
  - attention: scaled dot-product, rotary on Q/K (rotary_dim=32), heads=32 hd=64
  - ff: gate = silu(xn2@Wgate + bias1), out = (gate * (xn2@Wup + bias2)) @ Wdown + bias_out
This is the AUTHORITATIVE reference (not our BF16 CPU path).
"""
import math, os
import torch
import torch.nn.functional as F

D=2048; IC=128; COND=2048; LAYERS=36; HEADS=32; HD=64; FF=8192; ROT=32; FOURIER=256
DT = torch.float32

def _load(path, n):
    a = torch.from_file(path, dtype=torch.float32, size=n).clone()
    return a

class Ref:
    def __init__(self, wd):
        self.wd = wd
        def W(name, n): return _load(os.path.join(wd, name), n)
        self.pre_conv = W("preprocess_conv.bin", (2*IC+COND)*(2*IC+COND))
        self.proj_in  = W("proj_in.bin", D*(2*IC+COND))
        self.time_proj= W("time_proj.bin", FOURIER//2)
        self.time_w1  = W("time_w1.bin", D*FOURIER).reshape(D, FOURIER)
        self.time_b1  = W("time_b1.bin", D)
        self.time_w2  = W("time_w2.bin", D*D).reshape(D, D)
        self.time_b2  = W("time_b2.bin", D)
        self.proj_out = W("proj_out.bin", IC*D).reshape(IC, D)
        self.post_conv= W("postprocess_conv.bin", IC*IC).reshape(IC, IC)
        # block weights (F32)
        self.to_q=[]; self.to_k=[]; self.to_v=[]; self.to_out=[]; self.ff_in=[]; self.ff_out=[]
        self.n1w=[]; self.n1b=[]; self.n2w=[]; self.n2b=[]; self.ff_in_b=[]; self.ff_out_b=[]
        for l in range(LAYERS):
            p=f"blk_{l}_"
            self.to_q.append(W(p+"to_q.bin", D*D).reshape(D,D))
            self.to_k.append(W(p+"to_k.bin", D*D).reshape(D,D))
            self.to_v.append(W(p+"to_v.bin", D*D).reshape(D,D))
            self.to_out.append(W(p+"to_out_0.bin", D*D).reshape(D,D))
            self.ff_in.append(W(p+"ff_in_w.bin", 2*FF*D).reshape(2*FF, D))
            self.ff_out.append(W(p+"ff_out_w.bin", D*FF).reshape(D, FF))
            self.n1w.append(W(p+"norm1_w.bin", D)); self.n1b.append(W(p+"norm1_b.bin", D))
            self.n2w.append(W(p+"norm2_w.bin", D)); self.n2b.append(W(p+"norm2_b.bin", D))
            self.ff_in_b.append(W(p+"ff_in_b.bin", 2*FF))
            self.ff_out_b.append(W(p+"ff_out_b.bin", D))

    @staticmethod
    def _ln(x, w, b, eps=1e-5):
        mean = x.mean(-1, keepdim=True)
        var  = x.var(-1, unbiased=False, keepdim=True)
        return (x-mean)/torch.sqrt(var+eps) * w + b

    @staticmethod
    def _rotary(x, rotary_dim):
        # x: [len, heads, hd]; apply rotary to first rotary_dim channels
        b, h, d = x.shape
        rd = rotary_dim
        half = rd//2
        idx = torch.arange(half, dtype=torch.float32)
        inv = 1.0/(10000.0**(2*idx/rd))
        pos = torch.arange(b, dtype=torch.float32).unsqueeze(1)
        ang = pos*inv.unsqueeze(0)  # [b, half]
        cos = torch.cos(ang); sin = torch.sin(ang)
        out = x.clone()
        x0 = x[..., :rd]
        a = x0[..., :half]; bb = x0[..., half:2*half]
        # reshape to [b, h, half]
        a = a.view(b, h, half); bb = bb.view(b, h, half)
        a_rot = a*cos.unsqueeze(1) - bb*sin.unsqueeze(1)
        b_rot = bb*cos.unsqueeze(1) + a*sin.unsqueeze(1)
        out[..., :rd] = torch.cat([a_rot, b_rot], dim=-1).view(b, h, rd)
        return out

    def block(self, x, l, dbg=None):
        # x: [len, D]
        xn = self._ln(x, self.n1w[l], self.n1b[l])
        q = xn @ self.to_q[l].T
        k = xn @ self.to_k[l].T
        v = xn @ self.to_v[l].T
        q = q.view(-1, HEADS, HD); k = k.view(-1, HEADS, HD); v = v.view(-1, HEADS, HD)
        q = self._rotary(q, ROT); k = self._rotary(k, ROT)
        L = x.shape[0]
        out = torch.zeros((L, D), dtype=DT)
        scale = 1.0/math.sqrt(HD)
        for hh in range(HEADS):
            qh=qh_=None
            qh=q[:,hh,:]; kh=k[:,hh,:]; vh=v[:,hh,:]
            scores = (qh@kh.T)*scale
            w = F.softmax(scores, dim=-1)
            ctx = w@vh                      # [L, HD]
            out[:, hh*HD:(hh+1)*HD] = ctx   # scatter into [L, D]
        out = out @ self.to_out[l].T
        x = x + out
        xn2 = self._ln(x, self.n2w[l], self.n2b[l])
        gate_up = xn2 @ self.ff_in[l].T  # [len, 2*FF]
        gate = gate_up[:, :FF] + self.ff_in_b[l][:FF]
        up   = gate_up[:, FF:] + self.ff_in_b[l][FF:]
        h = gate * F.silu(up)
        ff_out = h @ self.ff_out[l].T + self.ff_out_b[l]
        x = x + ff_out
        if dbg is not None:
            dbg.setdefault(0, {})["ln1"] = xn
            dbg[0]["attn"] = out
        return x

    def time_embed(self, t):
        ang = 2.0*math.pi*t*self.time_proj  # [128]
        emb = torch.cat([torch.cos(ang), torch.sin(ang)])  # [256]
        mid = F.silu(emb @ self.time_w1.T + self.time_b1)
        return mid @ self.time_w2.T + self.time_b2  # [D]

    def forward_blocks(self, x, t, n_layers):
        """x: [L, D] (already post-proj_in, with time token prepended). Run n_layers blocks."""
        for l in range(n_layers):
            x = self.block(x, l)
        return x

    def forward_blocks_debug(self, x, t, n_layers, out_dir=None):
        """Like forward_blocks but also returns per-block intermediates for block 0."""
        dbg = {}
        for l in range(n_layers):
            x = self.block(x, l, dbg if l==0 else None)
        if out_dir and 0 in dbg:
            import numpy as np
            for k,v in dbg[0].items():
                np.asarray(v, dtype=np.float32).tofile(f"{out_dir}/pt_{k}_0.bin")
        return x

    def cosine(self, a, b):
        a=a.flatten().float(); b=b.flatten().float()
        return float(torch.dot(a,b)/(a.norm()*b.norm()+1e-12))
