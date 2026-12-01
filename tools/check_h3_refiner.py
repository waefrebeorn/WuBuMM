"""Reference check for the H3 conditioning stage (condition_proj + token_refiner).

Runs the two blocks in fp32 torch straight from the checkpoint and compares against the rows the C
engine wrote. The C output came out at ~1e14 rms, which is either a real explosion or a broken port;
this decides which, and gives the cosine that the one-to-one rule needs.
"""
import json, struct, sys
import numpy as np
import torch

CKPT = "D:/models/h3/minimax_h3_pi4step_f16.safetensors"
TEXT = sys.argv[1] if len(sys.argv) > 1 else "build/_dummy_text5120.f32"
CROWS = sys.argv[2] if len(sys.argv) > 2 else "build/_rows1.f32"

f = open(CKPT, "rb")
n = struct.unpack("<Q", f.read(8))[0]
hdr = json.loads(f.read(n))
base = 8 + n


def get(name, dtype=np.float32):
    e = hdr[name]
    s, t = e["data_offsets"]
    f.seek(base + s)
    raw = f.read(t - s)
    dt = {"F16": np.float16, "BF16": None, "F32": np.float32}[e["dtype"]]
    if dt is None:  # bf16 -> float32 by shifting
        a = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
        return torch.from_numpy(a.view(np.float32).copy()).reshape(e["shape"])
    return torch.from_numpy(np.frombuffer(raw, dtype=dt).astype(np.float32).copy()).reshape(e["shape"])


def rms(x, w, eps=1e-5):
    v = x.pow(2).mean(-1, keepdim=True)
    return x * torch.rsqrt(v + eps) * w


INNER = 7168
NHEAD = INNER // 128  # 56; the reference views q/k/v with the same num_heads (no GQA)


def heads(x, H=NHEAD, D=128):
    return x.view(x.shape[0], H, D)


def attn(x, p):
    q = heads(x @ get(p + "attn.qkv_proj.weight").T)
    k = heads(x @ get(p + "attn.qkv_proj.weight").T)
    return q, k


d = open(TEXT, "rb").read()
seq, dim = struct.unpack("<ii", d[:8])
text = torch.from_numpy(np.frombuffer(d[8:], dtype=np.float32).copy()).reshape(seq, dim)
print(f"text {seq} x {dim}")

H, HD = 5376, 128
NH = H // HD
print("hidden", H, "heads", NH)

W = get("condition_proj.weight")
b = get("condition_proj.bias")
print("condition_proj", tuple(W.shape), "bias", tuple(b.shape))
h = text @ W.T + b
print(f"after condition_proj: rms {h.pow(2).mean().sqrt():.4f} max {h.abs().max():.4f}")


def block(h, p):
    xn = rms(h, get(p + "norm1.weight"))
    qkv = xn @ get(p + "attn.qkv_proj.weight").T
    q, k, v = qkv[:, :INNER], qkv[:, INNER:2 * INNER], qkv[:, 2 * INNER:]
    q = rms(heads(q), get(p + "attn.q_norm.weight"))
    k = rms(heads(k), get(p + "attn.k_norm.weight"))
    v = heads(v)
    # full attention, GQA 8:1 like the DiT? print both if shapes disagree
    a = torch.nn.functional.scaled_dot_product_attention(
        q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1))
    a = a.transpose(0, 1).reshape(h.shape[0], INNER)
    h = h + a @ get(p + "attn.out_proj.weight").T
    xn = rms(h, get(p + "norm2.weight"))
    g = xn @ get(p + "mlp.fc1.weight")[:14336].T
    u = xn @ get(p + "mlp.fc1.weight")[14336:].T
    h = h + (torch.nn.functional.silu(g) * u) @ get(p + "mlp.fc2.weight").T
    print(f"  {p}: rms {h.pow(2).mean().sqrt():.4f} max {h.abs().max():.4f}")
    return h


for r in range(2):
    h = block(h, f"token_refiner.blocks.{r}.")
h = rms(h, get("token_refiner.final_norm.weight"))
print(f"final rms {h.pow(2).mean().sqrt():.4f} max {h.abs().max():.4f}")

c = open(CROWS, "rb").read()
cs, cd = struct.unpack("<ii", c[:8])
crows = torch.from_numpy(np.frombuffer(c[8:], dtype=np.float32).copy()).reshape(cs, -1)
print(f"C rows {cs} x {cd}: rms {crows.pow(2).mean().sqrt():.4f} max {crows.abs().max():.4f}")
if crows.shape == h.shape:
    a = crows.reshape(-1)
    bb = h.reshape(-1)
    cos = float((a @ bb) / (a.norm() * bb.norm() + 1e-30))
    print(f"cosine {cos:.9f}  max abs diff {float((a - bb).abs().max()):.6g}")
