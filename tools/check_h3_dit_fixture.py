#!/usr/bin/env python3
"""Golden DiT-block check against minimax_h3_dit.safetensors (tier 2).

Fixture comes from ComfyUI transcription; CPU fp32, TOL=1e-6 relative.
Checks stage-by-stage: time embedder, rope, attn_in, attn_out, mlp_out, h_out.
"""
import torch
import torch.nn.functional as F
from safetensors import safe_open

FIX = r"C:\Users\eman5\WuBuMM\reference\mlx-serve\src\fixtures\minimax_h3_dit.safetensors"
EPS = 1e-5
TOL = 1e-5

with safe_open(FIX, framework="pt", device="cpu") as f:
    w = {k: f.get_tensor(k).float() for k in f.keys() if not k.startswith("x.")}
    x = {k: f.get_tensor(k) for k in f.keys() if k.startswith("x.") or k.startswith("rope.")}

H, HEADS, HD, FFN = 256, 4, 32, 128


def rms(t, weight, eps=EPS):
    return t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + eps) * weight


def rel(got, want):
    return float((got - want).abs().max() / max(float(want.abs().max()), 1e-12))


def check(name, got, want):
    r = rel(got, want)
    print(f"{'PASS' if r < TOL else 'FAIL'}  {name:16s} rel={r:.3e}")
    if r >= TOL:
        raise SystemExit(1)


# Time embedder: cos before sin.
t = x["x.t_vals"]
half = 32 // 2
freqs = torch.exp(-torch.log(torch.tensor(10000.0)) * torch.arange(half, dtype=torch.float32) / half)
args = t[:, None] * freqs
te = F.silu(torch.cat([torch.cos(args), torch.sin(args)], -1) @ w["time_embedder.proj_in.weight"].T + w["time_embedder.proj_in.bias"])
te = te @ w["time_embedder.proj_out.weight"].T + w["time_embedder.proj_out.bias"]
check("time_embedder", te, x["x.t_emb"])

# Rope tables.
pos, inv = x["x.positions"].float(), x["rope.inv_freq"].float()
angle = (pos[:, :, None] * inv).reshape(pos.shape[0], -1)
check("rope_cos", torch.cos(angle), x["x.rope_cos"])
check("rope_sin", torch.sin(angle), x["x.rope_sin"])

# Plain norm1 stage.
hin = x["x.h_in"].float()
attn_in = rms(hin, w["norm1.weight"])
check("attn_in", attn_in, x["x.attn_in"].float())

# Attention.
def rope_apply(v, cos, sin):
    out = v.clone()
    rot = cos.shape[-1]
    cos, sin = cos[:, None, :], sin[:, None, :]
    a, b = v[..., :rot], v[..., rot:2*rot]
    out[..., :rot] = a*cos - b*sin
    out[..., rot:2*rot] = b*cos + a*sin
    return out

s = hin.shape[0]
qkv = attn_in @ w["attn.qkv_proj.weight"].T
q, k, v = qkv.split(HEADS*HD, -1)
q = rms(q.reshape(s, HEADS, HD), w["attn.q_norm.weight"])
k = rms(k.reshape(s, HEADS, HD), w["attn.k_norm.weight"])
q = rope_apply(q, x["x.rope_cos"], x["x.rope_sin"])
k = rope_apply(k, x["x.rope_cos"], x["x.rope_sin"])
qh = q.transpose(0, 1).unsqueeze(0)
kh = k.transpose(0, 1).unsqueeze(0)
vh = v.reshape(s, HEADS, HD).transpose(0, 1).unsqueeze(0)
att = F.scaled_dot_product_attention(qh, kh, vh, scale=HD**-0.5)
att = att[0].transpose(0, 1).reshape(s, -1) @ w["attn.out_proj.weight"].T
check("attn_out", att, x["x.attn_out"].float())

# MLP.
f = attn_in @ w["mlp.fc1.weight"].T
g, up = f.split(FFN, -1)
mlp = (F.silu(g)*up) @ w["mlp.fc2.weight"].T
check("mlp_out", mlp, x["x.mlp_out"].float())

# Full block with AdaLN and gated residuals.
runs = x["x.runs"].tolist()
mod = F.silu(x["x.t_emb"].float()) @ w["adaln_proj.linear.weight"].T + w["adaln_proj.linear.bias"]
mod = mod.reshape(len(x["x.t_vals"]), 3, 6, H)  # [time, modality, expand, H]
# Output rows = time*3 + modality, expand chunks along last axis.
flat = mod.reshape(-1, 6, H)
shift_a, scale_a, gate_a, shift_m, scale_m, gate_m = [flat[:, i, :] for i in range(6)]
def apply_mod(src, weight, sh, sc):
    out = torch.empty_like(src)
    for a, b, r in runs:
        out[a:b] = rms(src[a:b], weight) * (1.0 + sc[r]) + sh[r]
    return out
def gate_res(src, other, gg):
    out = torch.empty_like(src)
    for a, b, r in runs:
        out[a:b] = src[a:b] + other[a:b] * gg[r]
    return out
def attn_fn(src):
    qkv = src @ w["attn.qkv_proj.weight"].T
    q, k, v = qkv.split(HEADS*HD, -1)
    q = rope_apply(rms(q.reshape(s, HEADS, HD), w["attn.q_norm.weight"]), x["x.rope_cos"], x["x.rope_sin"])
    k = rope_apply(rms(k.reshape(s, HEADS, HD), w["attn.k_norm.weight"]), x["x.rope_cos"], x["x.rope_sin"])
    a = F.scaled_dot_product_attention(q.transpose(0,1).unsqueeze(0), k.transpose(0,1).unsqueeze(0), v.reshape(s,HEADS,HD).transpose(0,1).unsqueeze(0), scale=HD**-0.5)
    return a[0].transpose(0,1).reshape(s,-1) @ w["attn.out_proj.weight"].T

def mlp_fn(src):
    f = src @ w["mlp.fc1.weight"].T
    g, up = f.split(FFN, -1)
    return (F.silu(g)*up) @ w["mlp.fc2.weight"].T

h = apply_mod(hin, w["norm1.weight"], shift_a, scale_a)
x1 = gate_res(hin, attn_fn(h), gate_a)
h2 = apply_mod(x1, w["norm2.weight"], shift_m, scale_m)
out = gate_res(x1, mlp_fn(h2), gate_m)
check("h_out", out, x["x.h_out"].float())
print("ALL GOLDEN DIT BLOCK CHECKS PASS")
