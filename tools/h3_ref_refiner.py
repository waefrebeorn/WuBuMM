"""h3_ref_refiner.py — independent reference for the H3 token refiner.

The text path was the last component with NO external reference: tools/test_text_refine.c only
printed statistics, so a structural error in it could never be seen. Two such errors were found by
reading ComfyUI instead of our own code:

  1. qkv was indexed [head][q,k,v] (interleaved) while the reference splits the projection into
     three CONTIGUOUS blocks - comfy/ldm/minimax/model.py Attention.forward:
         q, k, v = self.qkv_proj(x).split(self.heads * self.head_dim, dim=-1)
  2. the harness hardcoded T=100 for a 76-token embedding, so a quarter of every dump was
     uninitialised memory.

This script implements the chain from the reference alone - condition_proj, two RefinerBlocks
(norm1 -> attention with per-head qk RMSNorm and no rope -> residual, norm2 -> silu-gated MLP ->
residual) and the trailing final_norm - and writes a dump in the same format as the C harness so
the two can be compared directly.

Reads ONLY the 19 refiner tensors via mmap slicing, so the 73 GB checkpoint is never paged in.

Usage: h3_ref_refiner.py <ckpt.safetensors> <raw_embeds.bin> <out.bin>
"""
import json
import struct
import sys

import numpy as np

TD, HID, HEADS, HD, FFN = 5120, 5376, 56, 128, 14336
EPS = 1e-5


class Reader:
    def __init__(self, path):
        self.p = open(path, 'rb')
        n = struct.unpack('<Q', self.p.read(8))[0]
        self.hdr = json.loads(self.p.read(n))
        self.base = 8 + n

    def get(self, name):
        t = self.hdr[name]
        off, end = t['data_offsets']
        self.p.seek(self.base + off)
        raw = self.p.read(end - off)
        dt = t['dtype']
        if dt == 'BF16':
            return (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(t['shape'])
        if dt == 'F16':
            return np.frombuffer(raw, np.float16).astype(np.float32).reshape(t['shape'])
        if dt == 'F32':
            return np.frombuffer(raw, np.float32).reshape(t['shape'])
        raise SystemExit('dtype ' + dt)


def rmsnorm(x, w, eps=EPS):
    return (x / np.sqrt((x * x).mean(-1, keepdims=True) + eps)) * w


def silu(x):
    return x / (1.0 + np.exp(-x))


def main():
    ckpt, rawp, outp = sys.argv[1], sys.argv[2], sys.argv[3]
    r = Reader(ckpt)

    raw = np.fromfile(rawp, dtype=np.float32)
    T = raw.size // TD
    x = raw[:T * TD].reshape(T, TD).astype(np.float32)
    print(f'tokens {T} x {TD}')

    # condition_proj
    x = x @ r.get('condition_proj.weight').T + r.get('condition_proj.bias')

    for blk in range(2):
        p = f'token_refiner.blocks.{blk}'
        # --- attention ---
        n1 = rmsnorm(x, r.get(f'{p}.norm1.weight'))
        qkv = n1 @ r.get(f'{p}.attn.qkv_proj.weight').T          # [T, 3*inner]
        inner = HEADS * HD
        q = qkv[:, :inner].reshape(T, HEADS, HD)
        k = qkv[:, inner:2 * inner].reshape(T, HEADS, HD)
        v = qkv[:, 2 * inner:].reshape(T, HEADS, HD)
        q = rmsnorm(q, r.get(f'{p}.attn.q_norm.weight'))
        k = rmsnorm(k, r.get(f'{p}.attn.k_norm.weight'))
        # per-head scaled dot-product attention
        s = np.einsum('thd,shd->hts', q, k) / np.sqrt(HD)
        s = s - s.max(-1, keepdims=True)
        e = np.exp(s)
        p_ = e / e.sum(-1, keepdims=True)
        o = np.einsum('hts,shd->thd', p_, v).reshape(T, inner)
        x = x + o @ r.get(f'{p}.attn.out_proj.weight').T
        # --- mlp ---
        n2 = rmsnorm(x, r.get(f'{p}.norm2.weight'))
        ff = n2 @ r.get(f'{p}.mlp.fc1.weight').T                 # [T, 2*ffn]
        gate, up = ff[:, :FFN], ff[:, FFN:]
        x = x + (silu(gate) * up) @ r.get(f'{p}.mlp.fc2.weight').T

    x = rmsnorm(x, r.get('token_refiner.final_norm.weight'))

    with open(outp, 'wb') as f:
        f.write(np.array([T, HID], dtype=np.int32).tobytes())
        f.write(x.astype(np.float32).tobytes())
    print(f'wrote {outp}  rms {np.sqrt((x ** 2).mean()):.4f}  range [{x.min():.4f}, {x.max():.4f}]')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
