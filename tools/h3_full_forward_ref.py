#!/usr/bin/env python3
"""Dense 50-block H3 full-forward reference oracle (matches h3_final.c parity mode).

Reads C's exact initial x from build/h3_final_x0.bin, loads real dequantized
weights from the pruned int8-convrot safetensors, runs one dense step with zero
rotary tables (same as h3_final.c), dumps build/h3_fullref/y_py.bin.
"""
import json
import math
import os
import struct
import numpy as np

MODEL = r"D:\code\Wan2GP\models\minimax_h3\MiniMax-H3-FL2VA-pruned_rank8_int8_convrot.safetensors"
OUT = "build/h3_fullref"
os.makedirs(OUT, exist_ok=True)
H, HEADS, HD = 5376, 56, 128
INNER = HEADS * HD
FFN, TE, SEQ, MOD, EPS, ROT = 14336, 8, 4, 3, 1e-5, 96
BLOCKS = int(os.environ.get("H3_BLOCKS", "50"))

with open(MODEL, "rb") as f:
    hlen = struct.unpack("<Q", f.read(8))[0]
    header = json.loads(f.read(hlen))
    data_off = 8 + hlen


def load(name):
    info = header[name]
    dt = info["dtype"]
    shape = tuple(info["shape"])
    a, b = info["data_offsets"]
    n = int(np.prod(shape))
    npdt = {"F32": np.float32, "BF16": np.uint16, "I8": np.int8, "U8": np.uint8}[dt]
    with open(MODEL, "rb") as f:
        f.seek(data_off + a)
        arr = np.frombuffer(f.read(n * np.dtype(npdt).itemsize), dtype=npdt).reshape(shape).copy()
    if dt == "BF16":
        arr = (arr.astype(np.uint32) << 16).view(np.float32)
    else:
        arr = arr.astype(np.float32)
    return arr


def dequant(name):
    w = load(name + ".weight")
    if header[name + ".weight"]["dtype"] == "I8":
        s = load(name + ".weight_scale")
        while s.ndim < w.ndim:
            s = s[..., None]
        w = w * s
    return w


def rms(a, w, eps=EPS):
    inv = 1.0 / np.sqrt(np.mean(a * a, axis=-1, keepdims=True) + eps)
    return (a * inv) * w


_x0_flat = np.fromfile("build/h3_final_x0.bin", dtype=np.float32)
SEQ = _x0_flat.size // H
x = _x0_flat.reshape(SEQ, H).copy()
print(f"SEQ from C x0: {SEQ}", flush=True)
# h3_final.c: temb[i] = sin(sigma * 10000^(-i/TE)) with sigma = 1.0 (step 0)
temb = np.array([math.sin(1.0 * math.pow(10000.0, -i / TE)) for i in range(TE)], dtype=np.float32)
idx = np.zeros(SEQ, dtype=np.int32)
# rc/rs are calloc'd in h3_final.c and never filled => no rotary
crot = np.zeros((SEQ, ROT), dtype=np.float32)
srot = np.zeros((SEQ, ROT), dtype=np.float32)

print(f"Loading {BLOCKS} real block weights from {MODEL}", flush=True)
for b in range(BLOCKS):
    p = f"blocks.{b}."
    qkv = dequant(p + "attn.qkv_proj")
    to_q, to_k, to_v = np.split(qkv, 3, axis=0)
    to_out = dequant(p + "attn.out_proj")
    fc1 = dequant(p + "mlp.fc1")
    ffg, ff1 = np.split(fc1, 2, axis=0)
    ff2 = dequant(p + "mlp.fc2")
    nq, nk = load(p + "attn.q_norm.weight"), load(p + "attn.k_norm.weight")
    n1, n2 = load(p + "norm1.weight"), load(p + "norm2.weight")
    aw = load(p + "adaln_proj.linear.weight")
    ab = load(p + "adaln_proj.linear.bias")

    silu_t = temb * (1.0 / (1.0 + np.exp(-temb)))
    A = (ab + aw @ silu_t).reshape(MOD, 6, H)
    row = int(idx[0])
    sa, sca, ga, sm, scm, gm = A[row]

    res = x.copy()
    h1 = rms(x, n1) * (1.0 + sca) + sa
    q = h1 @ to_q.T
    k = h1 @ to_k.T
    v = h1 @ to_v.T
    q = q.reshape(SEQ, HEADS, HD); k = k.reshape(SEQ, HEADS, HD); v = v.reshape(SEQ, HEADS, HD)
    q = rms(q, nq); k = rms(k, nk)   # zero rotary => no rotation
    scale = 1.0 / math.sqrt(HD)
    attn = np.zeros((SEQ, HEADS, HD), dtype=np.float32)
    for h in range(HEADS):
        sc = (q[:, h, :] @ k[:, h, :].T) * scale
        sc -= sc.max(axis=-1, keepdims=True)
        p_ = np.exp(sc); p_ /= p_.sum(axis=-1, keepdims=True)
        attn[:, h, :] = p_ @ v[:, h, :]
    x = res + ga * (attn.reshape(SEQ, INNER) @ to_out.T)
    res = x.copy()
    h2 = rms(x, n2) * (1.0 + scm) + sm
    up = h2 @ ff1.T
    g = h2 @ ffg.T
    ff = (g / (1.0 + np.exp(-g))) * up
    x = res + gm * (ff @ ff2.T)
    if b == 0:
        x.astype(np.float32).tofile(os.path.join(OUT, "y_py_b0.bin"))
    if b % 10 == 0:
        print(f"  block {b}: rms={np.sqrt(np.mean(x*x)):.4f}", flush=True)

# FinalLayer: same video-row-0 convention as h3_final.c
fn = load("final_layer.norm.weight")
faw = load("final_layer.adaln_proj.linear.weight")
fab = load("final_layer.adaln_proj.linear.bias")
vow = load("final_layer.video_out.weight")
vob = load("final_layer.video_out.bias")
aow = load("final_layer.audio_out.weight")
aob = load("final_layer.audio_out.bias")
st = temb * (1.0 / (1.0 + np.exp(-temb)))
fm = fab + faw @ st   # [2H]
hn = rms(x, fn)
hn = hn * (1.0 + fm[H:]) + fm[:H]
video = hn @ vow.T + vob
audio = hn @ aow.T + aob
video.astype(np.float32).tofile(os.path.join(OUT, "video_py.bin"))
audio.astype(np.float32).tofile(os.path.join(OUT, "audio_py.bin"))
print(f"FINAL video={video.shape} audio={audio.shape}")
y = x.astype(np.float32)
y.tofile(os.path.join(OUT, "y_py.bin"))
print(f"REFERENCE DONE rms={np.sqrt(np.mean(y*y)):.6f} -> {OUT}/y_py.bin")
