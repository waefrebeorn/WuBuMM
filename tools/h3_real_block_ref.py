#!/usr/bin/env python3
"""Real-weight H3 DiT block-0 parity reference (spec oracle).

Loads ACTUAL official/pruned int8-convrot weights from the Wan2GP checkpoint,
dequantizes them exactly as the engine expects, splits fused QKV / SwiGLU fc1,
and mirrors mlx-h3/src/mlx_h3/dit.py DiTBlock forward. Dumps raw F32 arrays to
build/h3ref_real/ for tools/h3_c_block.c (H3REF_DIR env) to consume.

This upgrades the earlier synthetic-only parity harness to a REAL spec oracle.
"""
import json
import os
import struct
import numpy as np

MODEL = os.environ.get(
    "H3_MODEL",
    r"D:\code\Wan2GP\models\minimax_h3\MiniMax-H3-FL2VA-pruned_rank8_int8_convrot.safetensors",
)
OUT = os.environ.get("H3REF_DIR", "build/h3ref_real")
BLOCK = int(os.environ.get("H3_BLOCK", "0"))
PFX = f"blocks.{BLOCK}."
os.makedirs(OUT, exist_ok=True)

H = 5376
HEADS = 56
HD = 128
INNER = HEADS * HD
FFN = 14336
TE_DIM = int(os.environ.get("H3_TE_DIM", "8"))
SEQ = int(os.environ.get("H3_SEQ", "8"))
MOD = 3
EPS = 1e-5
ROT_DIM = 96
ROPE_THETA = 10000.0

with open(MODEL, "rb") as f:
    hlen = struct.unpack("<Q", f.read(8))[0]
    header = json.loads(f.read(hlen))
    data_off = 8 + hlen


def load(name):
    info = header[PFX + name]
    dt = info["dtype"]
    shape = tuple(info["shape"])
    a, b = info["data_offsets"]
    n = int(np.prod(shape))
    npdt = {"F32": np.float32, "I8": np.int8, "U8": np.uint8,
            "BF16": np.uint16, "I64": np.int64}[dt]
    with open(MODEL, "rb") as f:
        f.seek(data_off + a)
        arr = np.frombuffer(f.read(n * np.dtype(npdt).itemsize), dtype=npdt).reshape(shape).copy()
    if dt == "BF16":
        arr = (arr.astype(np.uint32) << 16).view(np.float32)
    elif dt in ("I8", "U8"):
        arr = arr.astype(np.float32)
    else:
        arr = arr.astype(np.float32)
    return arr


def dequant(name):
    w = load(name + ".weight")
    s = load(name + ".weight_scale")
    while s.ndim < w.ndim:
        s = s[..., None]
    return w * s


def dump(name, arr):
    arr = np.ascontiguousarray(arr.astype(np.float32))
    arr.tofile(os.path.join(OUT, name + ".bin"))


print(f"Loading real block-{BLOCK} weights from {MODEL}")
qkv = dequant("attn.qkv_proj")          # [3*INNER, H]
to_q, to_k, to_v = np.split(qkv, 3, axis=0)
to_out = dequant("attn.out_proj")       # [H, INNER]
fc1 = dequant("mlp.fc1")               # [2*FFN, H] gate first
ffg, ff1 = np.split(fc1, 2, axis=0)
ff2 = dequant("mlp.fc2")
adaln_w = load("adaln_proj.linear.weight")
adaln_b = load("adaln_proj.linear.bias")
nq = load("attn.q_norm.weight")
nk = load("attn.k_norm.weight")
norm1 = load("norm1.weight")
norm2 = load("norm2.weight")
print(f"  shapes: q={to_q.shape} k={to_k.shape} v={to_v.shape} out={to_out.shape} "
      f"gate={ffg.shape} up={ff1.shape} down={ff2.shape} adaln={adaln_w.shape} te_dim={TE_DIM}")

assert to_q.shape == (INNER, H) and to_out.shape == (H, INNER)
assert ffg.shape == (FFN, H) and ff1.shape == (FFN, H) and ff2.shape == (H, FFN)
assert adaln_w.shape == (6 * MOD * H, TE_DIM), (adaln_w.shape, TE_DIM)

for k, v in dict(to_q=to_q, to_k=to_k, to_v=to_v, to_out=to_out, nq=nq, nk=nk,
                 ff1=ff1, ff2=ff2, ffg=ffg, adaln_w=adaln_w, adaln_b=adaln_b,
                 norm1=norm1, norm2=norm2).items():
    dump(k, v)

# Shared deterministic inputs (byte-identical for C and Python)
rng = np.random.RandomState(20260818)
x0 = (rng.randn(SEQ, H) * 0.02).astype(np.float32)
temb = (rng.randn(TE_DIM) * 0.05).astype(np.float32)
idx = np.full(SEQ, 1, dtype=np.int32)
pos = np.arange(SEQ, dtype=np.float32)
half = ROT_DIM // 2
freqs = ROPE_THETA ** (-2.0 * np.arange(half, dtype=np.float32) / ROT_DIM)
ang = pos[:, None] * freqs[None, :]
crot = np.concatenate([np.cos(ang), np.cos(ang)], axis=-1).astype(np.float32)
srot = np.concatenate([np.sin(ang), np.sin(ang)], axis=-1).astype(np.float32)
dump("x_in", x0); dump("temb", temb); dump("rotary_cos", crot); dump("rotary_sin", srot)
idx.tofile(os.path.join(OUT, "adaln_indices.bin"))


# ---- reference forward, mirrors mlx-h3 DiTBlock exactly (C-compatible eps/rope) ----
def rms(a, w, eps=EPS):
    inv = 1.0 / np.sqrt(np.mean(a * a, axis=-1, keepdims=True) + eps)
    return (a * inv) * w


def rope(a, c, s):
    hd = a.shape[-1]
    rd = min(ROT_DIM, hd)
    h = rd // 2
    out = a.copy()
    out[..., :h] = a[..., :h] * c[..., :h] - a[..., h:rd] * s[..., :h]
    out[..., h:rd] = a[..., :h] * s[..., :h] + a[..., h:rd] * c[..., :h]
    return out


silu = temb * (1.0 / (1.0 + np.exp(-temb)))
A = (adaln_b + adaln_w @ silu).reshape(MOD, 6, H)
row = 1
shift_a, scale_a, gate_a, shift_m, scale_m, gate_m = A[row]

x = x0.copy()
res = x.copy()
h1 = rms(x, norm1) * (1.0 + scale_a) + shift_a
q = h1 @ to_q.T
k = h1 @ to_k.T
v = h1 @ to_v.T
q = q.reshape(SEQ, HEADS, HD); k = k.reshape(SEQ, HEADS, HD); v = v.reshape(SEQ, HEADS, HD)
q = rope(rms(q, nq), crot[:, None, :], srot[:, None, :])
k = rope(rms(k, nk), crot[:, None, :], srot[:, None, :])
scale = 1.0 / np.sqrt(HD)
attn = np.zeros((SEQ, HEADS, HD), dtype=np.float32)
for h in range(HEADS):
    sc = (q[:, h, :] @ k[:, h, :].T) * scale
    sc -= sc.max(axis=-1, keepdims=True)
    p = np.exp(sc); p /= p.sum(axis=-1, keepdims=True)
    attn[:, h, :] = p @ v[:, h, :]
attn = attn.reshape(SEQ, INNER)
x = res + gate_a * (attn @ to_out.T)
res = x.copy()
h2 = rms(x, norm2) * (1.0 + scale_m) + shift_m
up = h2 @ ff1.T
g = h2 @ ffg.T
ff = (g / (1.0 + np.exp(-g))) * up
x = res + gate_m * (ff @ ff2.T)

dump("y_py", x)
print(f"REFERENCE OUTPUT rms={np.sqrt(np.mean(x*x)):.6f} min={x.min():.4f} max={x.max():.4f}")
print(f"OK -> {OUT}")
