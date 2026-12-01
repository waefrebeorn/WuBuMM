"""Golden for one H3 DiT block, from the checkpoint, in fp32.

Deliberately uses positions = 0 for every token, i.e. the rotary factor is the identity: this tests
modulation, qk-norm, attention, gate and the MLP in isolation. RoPE has its own gates (rope fixture,
rope unit, packed layout) so nothing is lost by factoring it out here.

Written from the reference source, not from the C:
    dit/_impl.py MiniMaxH3DiTBlock.forward    -> shift/scale/gate order, _modulate_gate
    attention.py _modulate_scale_shift        -> x*(1+scale)+shift
    attention.py _silu_mul                    -> gate, up = chunk(2, -1); silu(gate)*up
    dit/_impl.py MiniMaxH3Attention.forward   -> per-head qk RMSNorm, then split-half RoPE (identity)
"""
import json, struct, subprocess, sys
import numpy as np
import torch

CKPT = "D:/models/h3/minimax_h3_pi4step_f16.safetensors"
WD = "D:/models/h3_q8_weights"
MODE = sys.argv[1] if len(sys.argv) > 1 else '0'
STACK = MODE == 'stack'
BLOCK = 0 if STACK else int(MODE)
SEED = 1234
TOK = 8
H, IH, FD, HD = 5376, 7168, 14336, 128
NH = IH // HD

f = open(CKPT, "rb")
n = struct.unpack("<Q", f.read(8))[0]
hdr = json.loads(f.read(n))
base = 8 + n


def get(name):
    e = hdr[name]
    s, t = e["data_offsets"]
    f.seek(base + s)
    raw = f.read(t - s)
    if e["dtype"] == "F16":
        a = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
    elif e["dtype"] == "F32":
        a = np.frombuffer(raw, dtype=np.float32)
    else:
        a = (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
    return torch.from_numpy(a.copy()).reshape(e["shape"])


def run_block(x, bl):
    p = f"blocks.{bl}."
    def rms(x, w, eps=1e-5):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w
    

    # temb: row 512 of the curve table (t = 0.5, pos = 0.5 * 1024 exactly, no interpolation)
    tbl = np.fromfile(f"{WD}/adaln_t_table.f32", dtype=np.float32).reshape(1025, 8)
    temb = torch.from_numpy(tbl[512].copy())
    
    mod = get(p + "adaln_proj.linear.weight") @ temb + get(p + "adaln_proj.linear.bias")
    mod = mod.reshape(3, 6 * H)[0]                      # slot = t_idx*3 + tag, t_idx = 0, tag = 0 (video)
    shift_a, scale_a, gate_a, shift_m, scale_m, gate_m = mod.chunk(6, dim=0)
    
    x1 = rms(x, get(p + "norm1.weight"))
    x1 = x1 * (1.0 + scale_a) + shift_a
    if not STACK: print(f"  py x1     rms {x1.pow(2).mean().sqrt():.6f}")
    qkv = x1 @ get(p + "attn.qkv_proj.weight").T
    q, k, v = qkv[:, :IH], qkv[:, IH:2 * IH], qkv[:, 2 * IH:]
    def split(xx):
        return xx.view(TOK, NH, HD)
    if not STACK: print(f"  py q      rms {q.pow(2).mean().sqrt():.6f}")
    q = rms(split(q), get(p + "attn.q_norm.weight"))
    k = rms(split(k), get(p + "attn.k_norm.weight"))
    v = split(v)
    a = torch.nn.functional.scaled_dot_product_attention(q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1))
    a = a.transpose(0, 1).reshape(TOK, IH)
    if not STACK: print(f"  py attn   rms {a.pow(2).mean().sqrt():.6f} max {a.abs().max():.2f} amp {a.shape}")
    if not STACK: print(f"  py gate_a rms {gate_a.pow(2).mean().sqrt():.6f}")
    _o = a @ get(p + "attn.out_proj.weight").T
    if not STACK: print(f"  py out    rms {_o.pow(2).mean().sqrt():.6f}")
    x = x + gate_a * _o
    if not STACK: print(f"  py x_attn rms {x.pow(2).mean().sqrt():.6f}")
    x2 = rms(x, get(p + "norm2.weight"))
    x2 = x2 * (1.0 + scale_m) + shift_m
    if not STACK: print(f"  py x2     rms {x2.pow(2).mean().sqrt():.6f}")
    gu = x2 @ get(p + "mlp.fc1.weight").T
    g, u = gu.chunk(2, dim=-1)
    mx = (torch.nn.functional.silu(g) * u) @ get(p + "mlp.fc2.weight").T
    if not STACK: print(f"  py mlp    rms {mx.pow(2).mean().sqrt():.6f}  gate_m rms {gate_m.pow(2).mean().sqrt():.6f}")
    x = x + gate_m * mx
    
    return x

OUT = f"build/_blk{BLOCK}_want.f32"
rng = np.random.default_rng(SEED)
x_in = rng.standard_normal((TOK, H)).astype(np.float32)
x = torch.from_numpy(x_in.copy())
tbl_mod = np.fromfile(f"{WD}/adaln_t_table.f32", dtype=np.float32).reshape(1025, 8)
temb = torch.from_numpy(tbl_mod[512].copy())
if STACK:
    states = []
    for b in range(50):
        x = run_block(x, b)
        states.append(x.clone())
    import numpy as _np
    _np.concatenate([st.numpy().ravel() for st in states]).tofile("build/_stack_trace_torch.f32")
    print(f"stack 50 blocks: out rms {x.pow(2).mean().sqrt():.5f} max {x.abs().max():.5f}")
    OUT = "build/_stack_want.f32"
else:
    x = run_block(x, BLOCK)
    print(f"block {BLOCK}: out rms {x.pow(2).mean().sqrt():.5f} max {x.abs().max():.5f}")

# inputs the C harness needs: x_in, temb, and the expected output
with open(f"build/_blk{BLOCK}_x.f32", "wb") as fh:
    fh.write(struct.pack("<ii", TOK, H))
    fh.write(x_in.tobytes())
with open(f"build/_blk{BLOCK}_temb.f32", "wb") as fh:
    fh.write(temb.numpy().tobytes())
with open(OUT, "wb") as fh:
    fh.write(x.numpy().tobytes())
print(f"wrote build/_blk{BLOCK}_{{x,temb,want}}.f32")
