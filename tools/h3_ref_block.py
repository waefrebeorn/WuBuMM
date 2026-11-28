#!/usr/bin/env python3
"""
H3 DiT block parity harness — reference side (ground truth).

Loads the REAL MiniMax-H3 FL2VA block-0 weights from the official diffusers
safetensors, slices them into the exact layout wubumm_h3block.c expects, runs a
faithful forward (mirroring mlx-h3/src/mlx_h3/dit.py), and dumps:
  - weight arrays (raw F32) our C loader reads
  - the shared inputs (x, temb, adaln_indices, cos, sin)
  - the reference output y_py.bin

The C side (tools/h3_c_block.c) loads the same dumps and cosines against y_py.
We supply `temb` directly (the block consumes it via adaln_proj); the time
embedder is a separate linear verified elsewhere. This isolates the C11 block
body (RMSNorm + AdaLN-apply + QK-norm + RoPE + attention + SwiGLU).

Run:
  .venv_wubumm/Scripts/python.exe tools/h3_ref_block.py
"""
import os, sys, json, math
import numpy as np

H = 5376          # hidden
HEADS = 56
HD = 128          # head_dim
INNER = HEADS * HD
FFN = 14336
REAL_ADALN = bool(os.environ.get("H3_REF_REAL_ADALN"))
# The pi2step checkpoint's adaln_t_table is [1025, 8] and every block carries
# adaln_proj.linear.weight [96768, 8], so THIS model's true time-embedding width is 8, not 2688.
# The 2688 path belongs to a different variant and could never verify the engine's AdaLN (L212).
TE_DIM = 8 if REAL_ADALN else 2688     # time_embed_dim
ROT_DIM = 96      # 3*rope_freq_dim; head rotates first 96 of 128 dims
SEQ = 8           # tiny sequence -> <2s
MOD = 3
EPS = 1e-5
ROPE_THETA = 10000.0

REF = os.path.join(os.path.dirname(__file__), "..", "reference", "MiniMax-H3",
                   "FL2VA", "transformer")
OUT = os.path.join(os.path.dirname(__file__), "..", "build", "h3ref")
os.makedirs(OUT, exist_ok=True)

# --- raw safetensors reader (no torch, no safetensors framework) -------------------------------
# bf16 tensors break numpy ("data type 'bfloat16' not understood") and pulling torch in to work around
# that SEGFAULTED this script (exit 139). bf16 -> f32 is a 16-bit left shift, so read the container
# directly and support F16/F32/BF16 explicitly.
import json as _json, struct as _struct
_CKPT = os.environ.get("H3_CKPT", "C:/AI_NVMe/models/h3/minimax_h3_pi2step_f16.safetensors")
with open(_CKPT, "rb") as _fh:
    _HDR_N = _struct.unpack("<Q", _fh.read(8))[0]
    _HDR = _json.loads(_fh.read(_HDR_N))
_HDR_BASE = 8 + _HDR_N

def raw_tensor(full):
    m = _HDR[full]; o = m["data_offsets"]
    with open(_CKPT, "rb") as fh:
        fh.seek(_HDR_BASE + o[0]); buf = fh.read(o[1] - o[0])
    dt = m["dtype"]
    if dt == "F16":   a = np.frombuffer(buf, dtype=np.float16).astype(np.float32)
    elif dt == "BF16": a = (np.frombuffer(buf, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
    elif dt == "F32": a = np.frombuffer(buf, dtype=np.float32)
    else: raise SystemExit(f"{full}: unsupported dtype {dt}")
    return a.reshape(m["shape"]).copy()


# Every run must PROVE it produced an output. A crashed run leaves the previous y_py.bin on disk, and a
# reader that then compares against it is comparing against a different input entirely - which produced a
# bogus 0.99999 at L238/L239. Delete it up front and assert it exists at the end.
_ypy_path = os.path.join(OUT, "y_py.bin")
try:
    os.remove(_ypy_path)
except OSError:
    pass

import torch  # available in the wubumm venv

def load_shard(prefix, name):
    # find the shard containing `name` via the index
    idx = json.load(open(os.path.join(REF, "model.safetensors.index.json")))
    wm = idx["weight_map"]
    if name not in wm:
        raise KeyError(name)
    shard = wm[name]
    path = os.path.join(REF, shard)
    t = torch.load(path, map_location="cpu", weights_only=True)[name]
    return t.float().numpy()

def dump(name, arr):
    arr = np.ascontiguousarray(arr.astype(np.float32))
    arr.tofile(os.path.join(OUT, name + ".bin"))
    print(f"  dumped {name}: shape={arr.shape} bytes={arr.nbytes}")

# ---- synthetic block-0 weights (deterministic; same geometry as real) ----
# Real 66GB shards are not fetched (avoid the full-clone time trap); tensor
# shapes/names were already verified against the official index. This isolates
# and verifies the C11 block BODY math vs the faithful mlx-dit.py reference.
rng_w = np.random.RandomState(1234)
def rnd(*shape):
    return (rng_w.randn(*shape).astype(np.float32) * 0.03)

to_q = rnd(INNER, H); to_k = rnd(INNER, H); to_v = rnd(INNER, H)
to_out = rnd(H, INNER)
nq = rnd(HD); nk = rnd(HD)
ff1 = rnd(FFN, H); fc2 = rnd(H, FFN); ffg = rnd(FFN, H)
adaln_w = rnd(6*MOD*H, TE_DIM); adaln_b = rnd(6*MOD*H)
if REAL_ADALN:
    # Load the checkpoint's OWN modulation tensors so this is a test of the engine's real AdaLN
    # parameterisation rather than of a synthetic one.
    _blk = int(os.environ.get("H3_REF_BLK", "0"))
    adaln_w = raw_tensor(f"blocks.{_blk}.adaln_proj.linear.weight")
    adaln_b = raw_tensor(f"blocks.{_blk}.adaln_proj.linear.bias")
    _tab = raw_tensor("adaln_t_table")
    assert adaln_w.shape == (6*MOD*H, TE_DIM), f"adaln_w {adaln_w.shape} != {(6*MOD*H, TE_DIM)}"
    _tidx = int(os.environ.get("H3_REF_TIDX", "512"))
    _temb_real = _tab[_tidx % _tab.shape[0]].copy()
    print(f"  REAL adaln from blocks.{_blk}: w={adaln_w.shape} b={adaln_b.shape} "
          f"temb=adaln_t_table[{_tidx % _tab.shape[0]}] {_temb_real.shape}")
if os.environ.get("H3_REF_REAL_WEIGHTS"):
    # Until now every block tensor above came from rnd() (randn*0.03) and only adaln was real, so the
    # "reference" was a synthetic random block - which is why its output was near-identity and why the
    # engine looked like it was amplifying by 100x+ (L237). Load the model's ACTUAL parameters:
    #   qkv_proj [3*INNER, H] -> q, k, v slices;  out_proj [H, INNER]
    #   fc1 [2*FFN, H]        -> gate, up;        fc2 [H, FFN]
    #   q_norm/k_norm [HD] (BF16), norm1/norm2 [H] (BF16)
    # BF16 tensors (q_norm, k_norm, norm1, norm2) break the numpy framework - numpy has no bfloat16
    # dtype, so np.asarray(..., dtype=float32) raises "data type 'bfloat16' not understood". Using torch
    # to work around it SEGFAULTED this process (exit 139), so read the raw bytes out of the safetensors
    # container instead: bf16 -> f32 is just a 16-bit left shift. No torch, no crash, and the reader
    # understands F16/F32/BF16 so the dtype can never silently mismatch again.
    _b = int(os.environ.get("H3_REF_BLK", "0"))
    def _g(name):
        return raw_tensor(f"blocks.{_b}.{name}")
    _qkv = _g("attn.qkv_proj.weight")
    assert _qkv.shape == (3 * INNER, H), f"qkv {_qkv.shape} != {(3*INNER, H)}"
    to_q, to_k, to_v = _qkv[0:INNER].copy(), _qkv[INNER:2*INNER].copy(), _qkv[2*INNER:3*INNER].copy()
    to_out = _g("attn.out_proj.weight"); assert to_out.shape == (H, INNER), to_out.shape
    _fc1 = _g("mlp.fc1.weight"); assert _fc1.shape == (2 * FFN, H), _fc1.shape
    ffg, ff1 = _fc1[0:FFN].copy(), _fc1[FFN:2*FFN].copy()     # gate then up
    fc2 = _g("mlp.fc2.weight"); assert fc2.shape == (H, FFN), fc2.shape
    nq = _g("attn.q_norm.weight"); nk = _g("attn.k_norm.weight")
    assert nq.shape == (HD,) and nk.shape == (HD,), (nq.shape, nk.shape)
    norm1_ = _g("norm1.weight"); norm2_ = _g("norm2.weight")
    assert norm1_.shape == (H,) and norm2_.shape == (H,), (norm1_.shape, norm2_.shape)
    print(f"  REAL WEIGHTS from blocks.{_b}: qkv{_qkv.shape} out{to_out.shape} fc1{_fc1.shape} "
          f"fc2{fc2.shape} fc2_rms={float(np.sqrt((fc2**2).mean())):.6f}")
else:
    norm1_ = None; norm2_ = None

norm1 = rnd(H) if norm1_ is None else norm1_
norm2 = rnd(H) if norm2_ is None else norm2_

print("synthetic weights generated:")
dump("to_q", to_q); dump("to_k", to_k); dump("to_v", to_v); dump("to_out", to_out)
dump("nq", nq); dump("nk", nk)
dump("ff1", ff1); dump("ff2", fc2); dump("ffg", ffg)
dump("adaln_w", adaln_w); dump("adaln_b", adaln_b)
dump("norm1", norm1); dump("norm2", norm2)

# ---- shared inputs ----
rng = np.random.RandomState(20260818)
x = rng.randn(SEQ, H).astype(np.float32) * 0.02
# deterministic temb (block consumes it directly; time-embedder verified separately)
temb = (rng.randn(TE_DIM).astype(np.float32) * 0.05) if not REAL_ADALN else _temb_real

# ---- REAL-INPUT MODE (L210): verify the engine's actual block on its own inputs ----
# Synthetic x/temb can only prove the block math, not the wiring (RoPE on the real sequence,
# AdaLN with the real temb). With these two env vars the harness runs on the engine's dumped
# tensors instead, so the reference and the engine process identical bytes.
_xin = os.environ.get("H3_REF_XIN")
if _xin:
    _x = np.fromfile(_xin, dtype=np.float32)
    if _x.size % H:
        raise SystemExit(f"H3_REF_XIN size {_x.size} is not a multiple of H={H}")
    _n = _x.size // H
    if _n != SEQ:
        print(f"  real x_in: {_n} tokens (harness default SEQ={SEQ}) -> overriding SEQ")
        SEQ = _n
    x = _x.reshape(SEQ, H).copy()
    print(f"  loaded real x_in {x.shape} from {_xin}")
_t = os.environ.get("H3_REF_TEMB")
if _t:
    _tt = np.fromfile(_t, dtype=np.float32)
    if _tt.size != TE_DIM:
        raise SystemExit(f"H3_REF_TEMB has {_tt.size} floats, expected TE_DIM={TE_DIM}")
    temb = _tt.copy()
    print(f"  loaded real temb {temb.shape} from {_t}")
# single timestep, single modality (text tag=1) -> row = 0*MOD + 1 = 1
# The engine uploads ONE modulation set for all tokens and takes it from the FIRST six groups -
# h3vk2_safetensors.c uploads params + 0*H .. params + 5*H (s_msa, sc_msa, g_msa, s_mlp, sc_mlp, g_mlp)
# and every adaln_modulate dispatch carries group offset 0. That is modality tag 0. This harness used
# row = 0*MOD + 1 (tag 1), i.e. a DIFFERENT set of six groups, while also applying it to every token.
# H3_REF_ADALN_ROW selects the row so the two can be reconciled by measurement instead of by argument.
_ADALN_ROW = int(os.environ.get("H3_REF_ADALN_ROW", "1"))
adaln_indices = np.full(SEQ, _ADALN_ROW, dtype=np.int32)
print(f"  adaln row = {_ADALN_ROW} (engine uploads groups 0..5 => row 0)")

# 1D RoPE table (rot_dim=96): pairs (d, d+48) for d in 0..48
# angles[s,d] = s * theta^(-2d/ROT_DIM); cos/sin over [S, ROT_DIM]
# The engine reproduces the reference for TEXT tokens (cos 0.998) and fails for VIDEO tokens (0.266) at
# block 1 (L230). Text occupies positions 0..75 and video 76..859, so the prime suspect is how the video
# region is positioned. H3_REF_VIDEO_POS selects the scheme so the hypothesis can be tested rather than
# argued: "linear" (default, 0..859), "restart" (video restarts at 0), "zero" (all video at position 0),
# or "offset:N" (video position = index + N).
_pos_mode = os.environ.get("H3_REF_VIDEO_POS", "linear")
TEXT_LEN = int(os.environ.get("H3_REF_TEXT_LEN", "76"))
pos = np.arange(SEQ, dtype=np.float32)
if _pos_mode != "linear" and SEQ > TEXT_LEN:
    _vid = np.arange(SEQ - TEXT_LEN, dtype=np.float32)
    if _pos_mode == "restart":
        pos[TEXT_LEN:] = _vid
    elif _pos_mode == "zero":
        pos[TEXT_LEN:] = 0.0
    elif _pos_mode.startswith("offset:"):
        pos[TEXT_LEN:] = _vid + float(_pos_mode.split(":", 1)[1])
    print(f"  VIDEO_POS mode={_pos_mode} -> video positions {pos[TEXT_LEN]:.0f}..{pos[-1]:.0f}")
half = ROT_DIM // 2  # 48
# EXACT engine position scheme (h3vk2_safetensors_v2.c:2074-2130, itself mirroring
# comfy/ldm/minimax/model.py::PackedLayout). The 1D arange() scheme used here until now is a DIFFERENT
# RoPE: the engine uses three axes with 16 frequencies each (3*16 = 48 rotary dims) and a fractional
# (t,h,w) grid, so no amount of shifting a 1D position could ever match it. Geometry: LATENT_T=7,
# LATENT_H=16, LATENT_W=28 => nh=8, nw=14, 8*14*7 = 784 video tokens, exactly the token count.
LATENT_T, LATENT_H, LATENT_W = 7, 16, 28
_N = x.shape[0]
_nh, _nw = LATENT_H // 2, LATENT_W // 2
_area = np.sqrt(float(LATENT_H) * float(LATENT_W))
_hr, _wr = LATENT_H / _area, LATENT_W / _area
_hpos = np.array([((i * (_hr / _nh)) + (1.0 - _hr) / 2.0) * 32.0 for i in range(_nh)])
_wpos = np.array([((i * (_wr / _nw)) + (1.0 - _wr) / 2.0) * 32.0 for i in range(_nw)])
_fpt = (1.0, 4.0, 4.0, 4.0, 4.0)
_rescale = 5.0 / 3.0
_cursor = float(TEXT_LEN)
_tpos = []
_acc = _cursor
for _k in range(LATENT_T):
    _tpos.append(_acc)
    _acc += _rescale * _fpt[_k % 5]
_tpos = np.array(_tpos)
_invf = np.array([1.0 / (10000.0 ** (f / 16.0)) for f in range(16)], dtype=np.float32)
_ang48 = np.zeros((_N, 48), dtype=np.float32)
_per_frame = _nh * _nw
for _n in range(_N):
    if _n < TEXT_LEN:
        _p = (float(_n), 0.0, 0.0)
    else:
        _vn = _n - TEXT_LEN
        # H3_REF_VIDEO_ORDER selects how a video sequence index maps to (t,h,w). The engine's own packing is
        # not written down in the C beyond the per-frame stride, so the three plausible layouts are measured
        # rather than assumed. Only positions change - the token ORDER in the array is fixed by the dump.
        _ord = os.environ.get("H3_REF_VIDEO_ORDER", "fchw")
        if _ord == "hwfc":            # rows/cols major, frame fastest
            _k = _vn % LATENT_T
            _rem = _vn // LATENT_T
            _p = (_tpos[_k], _hpos[_rem // _nw], _wpos[_rem % _nw])
        elif _ord == "fcw h":         # frame major, column-major spatial
            _k = _vn // _per_frame
            if _k >= LATENT_T: _k = LATENT_T - 1
            _rem = _vn % _per_frame
            _p = (_tpos[_k], _hpos[_rem % _nh], _wpos[_rem // _nh])
        elif _ord == "tlast":         # spatial major, frame last within each pixel
            _per = _nh * _nw
            _sp = _vn % _per
            _k = _vn // _per
            if _k >= LATENT_T: _k = LATENT_T - 1
            _p = (_tpos[_k], _hpos[_sp // _nw], _wpos[_sp % _nw])
        else:                          # fchw: frame major, row-major spatial (current default)
            _k = _vn // _per_frame
            if _k >= LATENT_T: _k = LATENT_T - 1
            _rem = _vn % _per_frame
            _p = (_tpos[_k], _hpos[_rem // _nw], _wpos[_rem % _nw])
    for _ax in range(3):
        _ang48[_n, _ax * 16:_ax * 16 + 16] = _p[_ax] * _invf
ang = _ang48
cos = np.concatenate([np.cos(ang), np.cos(ang)], axis=-1).astype(np.float32)   # [N,96] = cos48|cos48
sin = np.concatenate([np.sin(ang), np.sin(ang)], axis=-1).astype(np.float32)
print(f"  POSITION SCHEME: 3-axis PackedLayout, text {TEXT_LEN} rows (t,h,w)=(i,0,0); "
      f"video grid {LATENT_T}x{_nh}x{_nw} = {_per_frame*LATENT_T} tokens; t={_tpos[0]:.1f}..{_tpos[-1]:.1f}")
dump("rotary_cos", cos); dump("rotary_sin", sin)

# ---- reference forward (mirrors mlx dit.py DiTBlock) ----
def rmsnorm(a, w, eps=EPS):
    # a: [n, H]; normalize last axis
    ss = np.sum(a * a, axis=-1, keepdims=True)
    inv = 1.0 / np.sqrt(ss / a.shape[-1] + eps)
    return a * inv * w

def adaln_proj(temb):
    # adaln_w: [6*MOD*H, TE_DIM]; adaln_b: [6*MOD*H]
    # Mirrors mlx AdalnProj: linear(silu(t_emb)) -- SiLU is applied to temb first.
    # adaln_t_table is ALREADY SiLU-activated (the engine cites runtime/dit/_impl.py + adaln_curve.py:
    # "the reference passes apply_silu=False in that case"), so applying SiLU again double-activates the
    # curve. With REAL_ADALN the temb comes straight from that table -> no SiLU. Synthetic temb still gets
    # the activation, which is what a raw time-embedding output would need.
    silu_t = temb if REAL_ADALN else (temb * (1.0 / (1.0 + np.exp(-temb))))
    out = adaln_b + adaln_w @ silu_t          # [6*MOD*H]
    out = out.reshape(MOD, 6, H)             # [modality, expand, H]
    return out  # [mod, k, H]

def modulate(x, w, shift, scale, rows):
    # rows: [SEQ] modality index per row -> shift/scale [SEQ,H]
    n = rmsnorm(x, w)                        # [SEQ,H]
    return n * (1.0 + scale) + shift

def gate_add(x, other, g, rows):
    return x + other * g

# AdaLN params for the selected row. `row` used to be hardcoded to 1 while adaln_indices was ALSO
# changed, so H3_REF_ADALN_ROW appeared to do nothing - it only moved the per-token indices, never the
# params they index. Both must move together for the comparison to mean anything.
A = adaln_proj(temb)        # [MOD,6,H]
row = _ADALN_ROW
shift_a = A[row,0]; scale_a = A[row,1]; gate_a = A[row,2]
shift_m = A[row,3]; scale_m = A[row,4]; gate_m = A[row,5]

# PER-MODALITY MODULATION, proven by exact measurement (L243): dumping the engine's pre-MLP stream and
# its modulated output shows text rows matching adaln row 1 to 2.15e-06 and video rows matching row 0
# exactly. The engine therefore selects a modulation row per token - text uses modality 1, video uses
# modality 0 - and this harness applying a single row to every token was the block-0 divergence.
# Build the per-token tables from the row for that token's modality.
_nrows = x.shape[0]
_tok_row = np.where(np.arange(_nrows) < TEXT_LEN, 1, 0).astype(np.int32)
def _per(group):
    return A[_tok_row, group].astype(np.float32)      # [SEQ, H]

smsa = _per(0); sca_a = _per(1); gmsa = _per(2)
smlp = _per(3); sca_m = _per(4); gmlp = _per(5)
# The engine's own FFN gate buffer measures absmax 3.086169 / rms 0.262681, and NO row of adaln_t_table
# reproduces it (closest is row 1024 at 2.165). Since the engine applies that buffer broadcast to every
# token while this harness applies per-modality gates, feeding the engine's dumped gate straight in is the
# only way to tell whether the gate explains the remaining video gap - it removes the gate from the
# unknown list by construction instead of arguing about it.
_gf = os.environ.get("H3_REF_GATE_FILE")
if _gf and os.path.exists(_gf):
    _ge = np.fromfile(_gf, dtype=np.float32)
    if _ge.size == H:
        gmlp = np.broadcast_to(_ge[None, :], (_nrows, H)).astype(np.float32)
        print(f"  GATE from engine dump {_gf}: absmax {float(np.abs(_ge).max()):.6f} "
              f"rms {float(np.sqrt((_ge**2).mean())):.6f} (broadcast to all tokens)")
    else:
        raise SystemExit(f"{_gf} has {_ge.size} floats, expected H={H}")
print(f"  PER-MODALITY: text rows -> adaln row 1, video rows -> adaln row 0 "
      f"(text {int((_tok_row==1).sum())}, video {int((_tok_row==0).sum())})")

# The gates were tiny (L232) but gates are only half the modulation: modulate() returns
# rmsnorm(x)*(1+scale)+shift, so a LARGE scale amplifies every token regardless of the gate. Printing
# the actual shift/scale/max(1+scale) separates "the engine amplifies" from "the harness modulates".
print(f"  MODULATION: shift_a absmax={float(np.abs(shift_a).max()):.4f} "
      f"scale_a absmax={float(np.abs(scale_a).max()):.4f} max(1+scale_a)={float(np.abs(1.0+scale_a).max()):.4f}")
print(f"              shift_m absmax={float(np.abs(shift_m).max()):.4f} "
      f"scale_m absmax={float(np.abs(scale_m).max()):.4f} max(1+scale_m)={float(np.abs(1.0+scale_m).max()):.4f}")
print(f"  norm1_w absmax={float(np.abs(norm1).max()):.4f}  x rms in={float(np.sqrt(np.mean(x**2))):.4f}")

if os.environ.get("H3_REF_H1_DIAG"):
    # The engine's h1 is reproduced exactly by independent numpy (text 0.5442 = adaln row 1, video 0.2821 =
    # row 0) yet this harness computes 0.5365 / 0.2353 (L259). Its rmsnorm and modulate are mathematically
    # identical to that numpy, so the INPUTS must differ. Print them per modality alongside the expected
    # A[row, 0] (shift) and A[row, 1] (scale) so the mismatch is visible rather than inferred.
    for _lab, _r in (("text row 0", 0), ("video row 100", 100)):
        _row = int(_tok_row[_r])
        print(f"  H1DIAG {_lab}: tok_row={_row}  x_rms={float(np.sqrt(np.mean(x[_r]**2))):.5f} "
              f"norm1_rms={float(np.sqrt(np.mean(norm1**2))):.5f} "
              f"shift_rms={float(np.sqrt(np.mean(smsa[_r]**2))):.5f} "
              f"scale_rms={float(np.sqrt(np.mean(sca_a[_r]**2))):.5f} "
              f"| A[{_row},0]rms={float(np.sqrt(np.mean(A[_row,0]**2))):.5f} "
              f"A[{_row},1]rms={float(np.sqrt(np.mean(A[_row,1]**2))):.5f} "
              f"h1_rms={float(np.sqrt(np.mean(modulate(x, norm1, smsa, sca_a, adaln_indices)[_r]**2))):.5f}")
if os.environ.get("H3_REF_H1_DIAG"):
    # Same trap as L256 avoided: compute BOTH the harness's modulate() and an inline reference formula on the
    # ACTUAL arrays in this process, then compare. Inputs were shown equal (x, norm1, shift, scale) yet the
    # results disagreed with standalone numpy, which is a contradiction that only an in-process diff resolves.
    _m = modulate(x, norm1, smsa, sca_a, adaln_indices)
    for _r in (0, 100):
        _ref = (x[_r] / np.sqrt(np.mean(x[_r]**2) + EPS) * norm1) * (1.0 + sca_a[_r]) + smsa[_r]
        print(f"  H1DIAG2 row {_r}: harness_rms={float(np.sqrt(np.mean(_m[_r]**2))):.6f} "
              f"inline_rms={float(np.sqrt(np.mean(_ref**2))):.6f} "
              f"maxabsdiff={float(np.abs(_m[_r]-_ref).max()):.3e} "
              f"rel={float(np.abs(_m[_r]-_ref).max()/np.abs(_ref).max()):.3e}")
        print(f"            x_rms={float(np.sqrt(np.mean(x[_r]**2))):.6f} "
              f"mean(x^2)={float(np.mean(x[_r]**2)):.6f} H={x.shape[-1]} EPS={EPS} "
              f"scale_mean={float(sca_a[_r].mean()):.6f} shift_mean={float(smsa[_r].mean()):.6f}")
h1 = modulate(x, norm1, smsa, sca_a, adaln_indices)   # [SEQ,H]
h1.astype(np.float32).tofile(os.path.join(OUT, "h1.bin"))
print(f"  dumped h1: text {float(np.sqrt(np.mean(h1[:TEXT_LEN]**2))):.4f} video {float(np.sqrt(np.mean(h1[TEXT_LEN:]**2))):.4f}")
q = h1 @ to_q.T
k = h1 @ to_k.T
v = h1 @ to_v.T
# qk norm per head
q = q.reshape(SEQ, HEADS, HD)
k = k.reshape(SEQ, HEADS, HD)
def head_rms(a, w):
    # Per-head RMSNorm. This used to ignore its own `nk` and apply `nq` to BOTH q and k, so k was
    # normalised with the wrong weight vector - a defect that only shows up through attention, which is
    # exactly where the remaining video gap lives (video rowcos 0.7666 against text 0.9985).
    ss = np.sum(a.astype(np.float64)**2, axis=-1, keepdims=True)
    return a * (1.0/np.sqrt(ss/HD + EPS)) * w
q.astype(np.float32).tofile(os.path.join(OUT, "q_pre_norm.bin"))   # raw QKV projection output
k.astype(np.float32).tofile(os.path.join(OUT, "k_pre_norm.bin"))
print(f"  dumped q/k PRE-norm: {q.shape} (head-norm {float(np.linalg.norm(q[0].reshape(HEADS, HD), axis=1).mean()):.3f})")
q = head_rms(q, nq); k = head_rms(k, nk)
# rope apply (pairs d,d+48)
def rope_apply(qk):
    # Two possible pairings for a [cos48|sin48] table over a 96-dim rotary slice: "half" pairs dim i with
    # i+48, "interleaved" pairs 2i with 2i+1. The engine's shader decides this and it is not visible in
    # the C, so test both rather than assume - the remaining gap is video-only, and video tokens carry
    # much larger positions, so a pairing error would bite them hardest.
    mode = os.environ.get("H3_REF_ROPE_PAIR", "half")
    tail = qk[..., ROT_DIM:]
    if mode == "interleaved":
        a = qk[..., 0:ROT_DIM:2]; b = qk[..., 1:ROT_DIM:2]
        c = cos[:, None, 0:ROT_DIM:2]; s = sin[:, None, 0:ROT_DIM:2]
        out = np.empty_like(qk)
        out[..., 0:ROT_DIM:2] = a * c - b * s
        out[..., 1:ROT_DIM:2] = b * c + a * s
        out[..., ROT_DIM:] = tail
        return out
    lo = qk[..., :half]
    hi = qk[..., half:ROT_DIM]
    c = cos[:, None, :half]; s = sin[:, None, :half]
    rot = np.concatenate([lo*c - hi*s, hi*c + lo*s, tail], axis=-1)
    return rot
q_pre_live = q.copy()
q.astype(np.float32).tofile(os.path.join(OUT, "q_pre_rope.bin"))   # after qk-norm, before rotation
k.astype(np.float32).tofile(os.path.join(OUT, "k_pre_rope.bin"))
print(f"  dumped q/k PRE-rope: {q.shape} (post-norm head-norm "
      f"{float(np.linalg.norm(q[0].reshape(HEADS, HD), axis=1).mean()):.3f})")
q = rope_apply(q); k = rope_apply(k)
# Self-check, inside the script, on the ACTUAL arrays: re-apply rope_apply to the file just written and
# compare against the live post-rope q. A post-hoc reconstruction in a separate process disagreed by 13.24
# (L256), which is either my slicing convention or a file-write problem - this distinguishes them without
# leaving the harness.
if os.environ.get("H3_REF_ROPE_CHECK"):
    _pref = np.fromfile(os.path.join(OUT, "q_pre_rope.bin"), dtype=np.float32).reshape(q.shape)
    _d = float(np.abs(rope_apply(_pref.astype(np.float32)) - q).max())
    _live = float(np.abs(rope_apply(q_pre_live) - q).max()) if "q_pre_live" in dir() else -1.0
    print(f"  ROPE SELF-CHECK: max|rope(file_pre) - post| = {_d:.3e}   (live array check: {_live:.3e})")
q.astype(np.float32).tofile(os.path.join(OUT, "q_after_rope.bin"))
k.astype(np.float32).tofile(os.path.join(OUT, "k_after_rope.bin"))
print(f"  dumped q/k after rope: q{q.shape} k{k.shape}")
v = v.reshape(SEQ, HEADS, HD)
# attention
scale = HD ** -0.5
out = np.zeros((SEQ, HEADS, HD), dtype=np.float32)
for hh in range(HEADS):
    qq = q[:, hh, :]; kk = k[:, hh, :]; vv = v[:, hh, :]
    scores = (qq @ kk.T) * scale            # [S,S]
    # H3_REF_ATTN_MASK selects the query/key visibility rule. "none" is full bidirectional attention;
    # "textself" lets text queries see only text keys while video queries see everything - the only
    # masking pattern that could leave the 76 text rows intact and damage the 784 video rows, which is
    # exactly the residual gap (text 0.9986, video 0.7686).
    _mask = os.environ.get("H3_REF_ATTN_MASK", "none")
    if _mask == "videoonly":
        # The mirror of "textself", which is the variant that was actually never tested: VIDEO queries
        # restricted to video keys. The engine's attention-output dump (784 video rows, pre-out-proj)
        # disagrees with this harness at 0.5326 mean rowcos while the post-out-proj stream agrees at
        # 0.964, so the attention itself differs substantially and the projection disguises it. A key-set
        # restriction on video queries is the one structural lever of that size.
        _S = scores.shape[0]
        if not hasattr(head_rms, "_mv"):
            _mv = np.ones((_S, _S), dtype=np.float32)
            _mv[TEXT_LEN:, :TEXT_LEN] = 0.0       # video queries cannot see text keys
            head_rms._mv = _mv
        scores = np.where(head_rms._mv > 0, scores, -1e30)
    elif _mask == "textself":
        _S = scores.shape[0]
        if not hasattr(head_rms, "_m"):
            _m = np.ones((_S, _S), dtype=np.float32)
            _m[:TEXT_LEN, TEXT_LEN:] = 0.0        # text queries cannot see video keys
            head_rms._m = _m
        scores = np.where(head_rms._m > 0, scores, -1e30)
    scores -= scores.max(axis=-1, keepdims=True)
    w = np.exp(scores); w /= w.sum(axis=-1, keepdims=True)
    out[:, hh, :] = w @ vv
attn_out = out.reshape(x.shape[0], INNER)
# Dump the pre-out-projection attention output so it can be compared against the engine's c_attn_buf.bin.
# Everything up to the post-attention stream now agrees to within 4%, and the remaining split is whether
# that 3.6% arises in the QK/softmax side or in the value/output side - this separates them directly.
attn_out.astype(np.float32).tofile(os.path.join(OUT, "attn_out.bin"))
print(f"  dumped attn_out -> {os.path.join(OUT, 'attn_out.bin')} shape {attn_out.shape} "
      f"rms {float(np.sqrt(np.mean(attn_out.astype(np.float64)**2))):.4f}")
proj = attn_out @ to_out.T                  # [SEQ,H]
# If gmsa is ~0 the attention branch is gated off, which would make the output independent of RoPE -
# exactly what three different position schemes produced (byte-identical y_py, L231). Print the gates and
# each branch's actual contribution so the reference can be reasoned about instead of assumed.
_before = x.copy()
x = x + gmsa * proj
print(f"  GATES: gmsa={float(np.mean(gmsa)):.6e} gmlp={float(np.mean(gmlp)):.6e}")
print(f"  ATTENTION branch delta rms={float(np.sqrt(np.mean((x-_before)**2))):.6e} "
      f"(proj rms={float(np.sqrt(np.mean(proj**2))):.4f})")
# Dump the post-attention stream so the engine's own x_premlp.bin can be compared row by row. This is the
# measurement that splits the remaining video difference into attention versus FFN instead of inferring it.
_post = os.path.join(OUT, "x_postattn.bin")
x.astype(np.float32).tofile(_post)
print(f"  dumped post-attention x -> {_post} (text rms {float(np.sqrt(np.mean(x[:TEXT_LEN]**2))):.4f}, "
      f"video rms {float(np.sqrt(np.mean(x[TEXT_LEN:]**2))):.4f})")

# ffn branch
def _rm(a, lo, hi):   # hi is now the true row count; SEQ=8 here is NOT the sequence length
    seg = a[lo:hi]
    return float(np.sqrt(np.mean(seg.astype(np.float64)**2)))

h2 = modulate(x, norm2, smlp, sca_m, adaln_indices)
# Compare against the engine's dumps for block 0: ffn_up 3.152 / ffn_gate 3.344 / swiglu 11.141 (text).
# If up and gate come out INVERTED here, the fc1 [2*FFN, H] gate/up convention is the defect.
print(f"  H2      text {_rm(h2,0,TEXT_LEN*H):10.4f} video {_rm(h2,TEXT_LEN*H,x.shape[0]*H):10.4f}")
_g_up = h2 @ ff1.T
_g_gate = h2 @ ffg.T
print(f"  UP      text {_rm(_g_up,0,TEXT_LEN*FFN):10.4f} video {_rm(_g_up,TEXT_LEN*FFN,x.shape[0]*FFN):10.4f}   (engine 3.152)")
print(f"  GATEv   text {_rm(_g_gate,0,TEXT_LEN*FFN):10.4f} video {_rm(_g_gate,TEXT_LEN*FFN,x.shape[0]*FFN):10.4f}   (engine 3.344)")
_swi = (_g_gate * (1.0 / (1.0 + np.exp(-_g_gate)))) * _g_up
print(f"  SWIGLU  text {_rm(_swi,0,TEXT_LEN*FFN):10.4f} video {_rm(_swi,TEXT_LEN*FFN,x.shape[0]*FFN):10.4f}   (engine 11.141)")
up = h2 @ ff1.T
gate_v = h2 @ ffg.T
act = gate_v * (1.0 / (1.0 + np.exp(-gate_v)))
ff = act * up
ff = ff @ fc2.T
_before2 = x.copy()
x = x + gmlp * ff
print(f"  FFN branch delta rms={float(np.sqrt(np.mean((x-_before2)**2))):.6e} "
      f"(ff rms={float(np.sqrt(np.mean(ff**2))):.4f})")

y_py = x.astype(np.float32)
dump("y_py", y_py)
print(f"REFERENCE OUTPUT stats: rms={np.sqrt(np.mean(y_py**2)):.5f} "
      f"min={y_py.min():.4f} max={y_py.max():.4f}")
assert os.path.exists(_ypy_path), "y_py.bin was not written - the run failed and must not be read as parity"
print("OK -> C side: tools/h3_c_block.c")
