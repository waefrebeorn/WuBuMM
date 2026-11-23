#!/usr/bin/env python3
"""Dense block-0 oracle for the Vulkan DiT tool, using its exact saved inputs.

Mirrors h3vk2_safetensors_v2.c: c_patches [784,96] -> patch_proj, Qwen3-VL raw
[100,5120] -> condition_proj * 0.04, text tokens first, adaln_t_table[1024]+SiLU,
per-tag modulation (text=1, video=0), rotary from c_cos_sin.bin.
Dumps build/vulkan_block0_y_py.bin for direct comparison with c_block0_output.bin.
"""
import json
import os
import struct
import numpy as np

MODEL = r"D:\code\Wan2GP\models\minimax_h3\MiniMax-H3-FL2VA-pruned_rank8_int8_convrot.safetensors"
H, HEADS, HD = 5376, 56, 128
INNER, FFN, TE, MOD, EPS = HEADS * HD, 14336, 8, 3, 1e-5
TEXT = 100
NPATCH = 784
AROWS = 84 if os.environ.get("H3_AUDIO_ROWS") else 0
VSTART = TEXT + AROWS
TOK = VSTART + NPATCH

with open(MODEL, "rb") as f:
    hl = struct.unpack("<Q", f.read(8))[0]
    hdr = json.loads(f.read(hl))
    base = 8 + hl


def load(name):
    ti = hdr[name]
    dt = ti["dtype"]
    sh = tuple(ti["shape"])
    a, b = ti["data_offsets"]
    n = int(np.prod(sh))
    npdt = {"F32": np.float32, "BF16": np.uint16, "I8": np.int8, "F16": np.float16}[dt]
    with open(MODEL, "rb") as f:
        f.seek(base + a)
        v = np.frombuffer(f.read(n * np.dtype(npdt).itemsize), dtype=npdt).reshape(sh).copy()
    if dt == "BF16":
        v = (v.astype(np.uint32) << 16).view(np.float32)
    return v.astype(np.float32)


def deq(name):
    w = load(name + ".weight")
    if hdr[name + ".weight"]["dtype"] == "I8":
        s = load(name + ".weight_scale")
        while s.ndim < w.ndim:
            s = s[..., None]
        w = w * s
    return w


# Exact tool inputs
patches = np.fromfile("build/c_patches.bin", dtype=np.float32).reshape(NPATCH, 96)
raw = np.fromfile("build/qwen3vl_text_embeds.bin", dtype=np.float32).reshape(TEXT, 5120)
cs = np.fromfile("build/c_cos_sin.bin", dtype=np.float32).reshape(TOK, 96)
pw = load("video_patch_proj.weight")
pb = load("video_patch_proj.bias")
cw = load("condition_proj.weight")
cb = load("condition_proj.bias")
text = (cb[None, :] + raw @ cw.T) * 0.04
video = patches @ pw.T + pb
if AROWS:
    an = np.fromfile("build/audio_noise.bin", dtype=np.float32).reshape(AROWS, 32)
    aw = load("audio_patch_proj.weight")   # [H,32]
    ab = load("audio_patch_proj.bias")
    audio = an @ aw.T + ab
    x = np.concatenate([text, audio, video], axis=0).astype(np.float32)
else:
    x = np.concatenate([text, video], axis=0).astype(np.float32)
x_in = x.copy()

tbl = load("adaln_t_table")
emb = tbl[1024]
emb = emb / (1.0 + np.exp(-emb))
BI = int(os.environ.get("H3_BLOCK", "0"))
p = f"blocks.{BI}."
aw, ab = load(p + "adaln_proj.linear.weight"), load(p + "adaln_proj.linear.bias")
params = ab + aw @ emb   # [18H]
qkv = deq(p + "attn.qkv_proj")
to_q, to_k, to_v = np.split(qkv, 3, axis=0)
to_out = deq(p + "attn.out_proj")
fc1 = deq(p + "mlp.fc1")
ffg, ff1 = np.split(fc1, 2, axis=0)
ff2 = deq(p + "mlp.fc2")
nq, nk = load(p + "attn.q_norm.weight"), load(p + "attn.k_norm.weight")
n1, n2 = load(p + "norm1.weight"), load(p + "norm2.weight")


def rms(a, w):
    return a * (1.0 / np.sqrt(np.mean(a * a, axis=-1, keepdims=True) + EPS)) * w


def rope(a):
    half = 48
    out = a.copy()
    c = cs[..., None, :]   # [TOK,1,96] broadcasts over heads
    co, si = c[..., :half], c[..., half:96]
    out[..., :half] = a[..., :half] * co - a[..., half:96] * si
    out[..., half:96] = a[..., :half] * si + a[..., half:96] * co
    return out


idx = np.array([1] * TEXT + [2] * AROWS + [0] * NPATCH, dtype=np.int32)
res = x.copy()
h1 = np.zeros_like(x)
for s in range(TOK):
    base_g = int(idx[s]) * 6 * H
    h1[s] = rms(x[s:s+1], n1)[0] * (1.0 + params[base_g + H:base_g + 2*H]) + params[base_g:base_g + H]
q = h1 @ to_q.T; k = h1 @ to_k.T; v = h1 @ to_v.T
q.reshape(TOK, INNER).astype(np.float32).tofile("build/vulkan_q_pre_norm_py.bin")
q = q.reshape(TOK, HEADS, HD); k = k.reshape(TOK, HEADS, HD); v = v.reshape(TOK, HEADS, HD)
q = rope(rms(q, nq)); k = rope(rms(k, nk))
q.reshape(TOK, INNER).astype(np.float32).tofile("build/vulkan_q_post_rope_py.bin")
k.reshape(TOK, INNER).astype(np.float32).tofile("build/vulkan_k_post_rope_py.bin")
scale = 1.0 / np.sqrt(HD)
attn = np.zeros((TOK, HEADS, HD), dtype=np.float32)
for h in range(HEADS):
    sc = (q[:, h, :] @ k[:, h, :].T) * scale
    sc -= sc.max(axis=-1, keepdims=True)
    pr = np.exp(sc); pr /= pr.sum(axis=-1, keepdims=True)
    attn[:, h, :] = pr @ v[:, h, :]
attn.reshape(TOK, INNER).astype(np.float32).tofile("build/vulkan_attn_py.bin")
outproj = attn.reshape(TOK, INNER) @ to_out.T
outproj.astype(np.float32).tofile("build/vulkan_out_proj_py.bin")
x = res.copy()
for s in range(TOK):
    base_g = int(idx[s]) * 6 * H
    x[s] = res[s] + params[base_g + 2*H:base_g + 3*H] * outproj[s]
x.reshape(TOK, H).astype(np.float32).tofile("build/vulkan_res1_py.bin")
res = x.copy()
h2 = np.zeros_like(x)
for s in range(TOK):
    base_g = int(idx[s]) * 6 * H
    h2[s] = rms(x[s:s+1], n2)[0] * (1.0 + params[base_g + 4*H:base_g + 5*H]) + params[base_g + 3*H:base_g + 4*H]
up = h2 @ ff1.T
g = h2 @ ffg.T
g.astype(np.float32).tofile("build/vulkan_ffn_gate_py.bin")
ff = (g / (1.0 + np.exp(-g))) * up
for s in range(TOK):
    base_g = int(idx[s]) * 6 * H
    x[s] = res[s] + params[base_g + 5*H:base_g + 6*H] * (ff[s] @ ff2.T)

x_in.astype(np.float32).tofile("build/vulkan_block0_x_py.bin")
if AROWS:
    x[VSTART:].astype(np.float32).tofile("build/vulkan_block0_video_py.bin")
h1.astype(np.float32).tofile("build/vulkan_block0_h1_py.bin")
x.astype(np.float32).tofile("build/vulkan_block0_y_py.bin")
print("oracle dumped", x.shape, "rms", float(np.sqrt(np.mean(x*x))))
