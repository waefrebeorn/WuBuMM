"""h3_refiner_ref.py — reference implementation of H3's prompt refiner, to check
the C engine's text rows.

Mirrors runtime/dit/_impl.py:
    refine_prompt_embeds = token_refiner(condition_proj(text))
    TokenRefinerBlock: x += attn(norm1(x)); x += mlp(norm2(x))     (no RoPE)
    TokenRefiner: 2 blocks then final_norm
    MiniMaxH3Attention: qkv_proj -> chunk(3) -> per-head RMSNorm on q,k -> SDPA(scale=head_dim**-0.5) -> out_proj
    MiniMaxH3MLP: SwiGLU with the gate in the FIRST half of fc1

Compares against the engine's injected text rows (rows 0:n_text of
build/c_block_input_full.bin, which are exactly the refined embeddings).

Usage: h3_refiner_ref.py <ckpt> <raw_embeds.bin> [--engine build/c_block_input_full.bin] [--n-text 76]
"""
import argparse
import json
import struct

import numpy as np

H = 5376
TXT = 5120
IH = 7168
FD = 14336
HEADS = 56
HD = 128
EPS = 1e-5


class ST:
    def __init__(self, path):
        self.f = open(path, 'rb')
        n = struct.unpack('<Q', self.f.read(8))[0]
        self.h = json.loads(self.f.read(n))
        self.h.pop('__metadata__', None)
        self.base = 8 + n

    def np(self, name):
        ti = self.h[name]
        dt = {'F32': np.float32, 'F16': np.float16, 'BF16': np.uint16, 'I8': np.int8, 'U8': np.uint8}[ti['dtype']]
        s, e = ti['data_offsets']
        self.f.seek(self.base + s)
        a = np.frombuffer(self.f.read(e - s), dtype=dt)
        if ti['dtype'] == 'BF16':
            a = (a.astype(np.uint32) << 16).view(np.float32)
        return a.reshape(ti['shape']).astype(np.float32)


def lin(st, pre, x):
    y = x @ st.np(pre + '.weight').T
    if pre + '.bias' in st.h:
        y = y + st.np(pre + '.bias')
    return y


def rmsnorm(x, w, eps=EPS):
    v = x.astype(np.float64)
    inv = 1.0 / np.sqrt((v * v).mean(-1, keepdims=True) + eps)
    return (v * inv).astype(np.float32) * w


def per_head_rmsnorm(x, w, heads=HEADS, hd=HD, eps=EPS):
    b = x.reshape(x.shape[0], heads, hd).astype(np.float64)
    inv = 1.0 / np.sqrt((b * b).mean(-1, keepdims=True) + eps)
    return (b * inv).astype(np.float32).reshape(x.shape[0], heads * hd) * np.tile(w, heads)


def softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def attn(st, pre, x, heads=HEADS, hd=HD):
    qkv = lin(st, pre + '.qkv_proj', x)
    q, k, v = np.split(qkv, 3, axis=-1)
    q = per_head_rmsnorm(q, st.np(pre + '.q_norm.weight'), heads, hd)
    k = per_head_rmsnorm(k, st.np(pre + '.k_norm.weight'), heads, hd)
    n = x.shape[0]
    q = q.reshape(n, heads, hd).transpose(1, 0, 2)      # [heads, n, hd]
    k = k.reshape(n, heads, hd).transpose(1, 0, 2)
    v = v.reshape(n, heads, hd).transpose(1, 0, 2)
    s = (q @ k.transpose(0, 2, 1)) * (1.0 / np.sqrt(hd))
    a = softmax(s.astype(np.float64)).astype(np.float32)
    o = (a @ v).transpose(1, 0, 2).reshape(n, heads * hd)
    return lin(st, pre + '.out_proj', o)


def mlp(st, pre, x):
    h = lin(st, pre + '.fc1', x)
    gate, up = np.split(h, 2, axis=-1)                   # gate FIRST half
    act = (gate / (1.0 + np.exp(-gate))) * up
    return lin(st, pre + '.fc2', act)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ckpt')
    ap.add_argument('raw')
    ap.add_argument('--engine', default='build/c_block_input_full.bin')
    ap.add_argument('--n-text', type=int, default=76)
    a = ap.parse_args()

    st = ST(a.ckpt)
    raw = np.fromfile(a.raw, dtype=np.float32).reshape(-1, TXT)[:a.n_text]
    x = lin(st, 'condition_proj', raw)
    print('condition_proj out rms %.4f' % float(np.sqrt((x ** 2).mean())))
    for b in range(2):
        pre = 'token_refiner.blocks.%d' % b
        x = x + attn(st, pre + '.attn', rmsnorm(x, st.np(pre + '.norm1.weight')))
        x = x + mlp(st, pre + '.mlp', rmsnorm(x, st.np(pre + '.norm2.weight')))
        print('  refiner block %d out rms %.4f' % (b, float(np.sqrt((x ** 2).mean()))))
    x = rmsnorm(x, st.np('token_refiner.final_norm.weight'))
    print('refined rms %.4f  (final_norm.weight rms %.4f)' %
          (float(np.sqrt((x ** 2).mean())), float(np.sqrt((st.np('token_refiner.final_norm.weight') ** 2).mean()))))

    try:
        eng = np.fromfile(a.engine, dtype=np.float32).reshape(-1, H)[:a.n_text]
    except Exception as exc:                              # noqa: BLE001
        print('engine rows unavailable: %s' % exc)
        return 0
    A = x.ravel().astype(np.float64)
    B = eng.ravel().astype(np.float64)
    cos = float((A * B).sum() / np.sqrt((A * A).sum() * (B * B).sum()))
    print('engine text rows vs reference: cos %.6f  rms %.4f vs %.4f' %
          (cos, float(np.sqrt((A * A).mean())), float(np.sqrt((B * B).mean()))))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
