"""h3_enc_probe2.py — prove the checkpoint's quant formats dequantize correctly.

Formats in `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors`:
  * NVFP4 linears: `.weight` U8 [N, K/2] (two E2M1 nibbles per byte, low = even K),
    `.weight_scale` F8_E4M3 [N, K/16] (per-row, per-16-K group),
    `.weight_scale_2` F32 [] (per-tensor).
      w[n,k] = e2m1(nibble) * scale_e4m3[n, k//16] * scale_2
  * `model.embed_tokens.weight` I8 [V, H] + F32 scale [V, 1] (per-row).
  * `model.norm.weight` is ABSENT — H3 consumes the UNNORMALIZED layer output.
"""
import json
import struct

import numpy as np
import torch

CK = 'C:/AI_NVMe/pi3/models/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors'
FP4 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=torch.float32)


class Reader:
    def __init__(self, path):
        self.f = open(path, 'rb')
        n = struct.unpack('<Q', self.f.read(8))[0]
        self.hdr = json.loads(self.f.read(n))
        self.base = 8 + n
        self.hdr.pop('__metadata__', None)

    def raw(self, name):
        a, b = self.hdr[name]['data_offsets']
        self.f.seek(self.base + a)
        return self.f.read(b - a)

    def tensor(self, name, np_dtype=None):
        info = self.hdr[name]
        shp = tuple(info['shape']) if info['shape'] else ()
        dt = np_dtype or {'F32': np.float32, 'F16': np.float16, 'I8': np.int8,
                          'U8': np.uint8, 'BF16': np.uint16}[info['dtype']]
        return np.frombuffer(self.raw(name), dtype=dt).reshape(shp)

    def fp8(self, name):
        info = self.hdr[name]
        u = torch.frombuffer(bytearray(self.raw(name)), dtype=torch.uint8)
        return u.view(torch.float8_e4m3fn).float().reshape(tuple(info['shape']))


def dequant_linear(r, base):
    """-> float32 [N, K] weight."""
    q = torch.frombuffer(bytearray(r.raw(base + '.weight')), dtype=torch.uint8)
    shp = r.hdr[base + '.weight']['shape']
    q = q.reshape(shp[0], shp[1])
    lo = FP4[(q & 0x0F).long()]
    hi = FP4[(q >> 4).long()]
    n, k2 = q.shape
    k = k2 * 2
    w = torch.empty((n, k), dtype=torch.float32)
    w[:, 0::2] = lo
    w[:, 1::2] = hi
    sc = r.fp8(base + '.weight_scale')
    if sc.shape[1] != k // 16:
        raise SystemExit('scale shape %s vs k/16=%d for %s' % (tuple(sc.shape), k // 16, base))
    w *= sc.repeat_interleave(16, dim=1)[:, :k]
    if base + '.weight_scale_2' in r.hdr:
        w *= float(r.tensor(base + '.weight_scale_2').reshape(-1)[0])
    return w


def dequant_embedding(r):
    q = torch.from_numpy(r.tensor('model.embed_tokens.weight', np.int8).copy()).float()
    sc = torch.from_numpy(r.tensor('model.embed_tokens.weight_scale').copy()).float().reshape(-1, 1)
    return q * sc


if __name__ == '__main__':
    r = Reader(CK)
    print('tensors:', len(r.hdr))
    for base in ['model.layers.0.self_attn.q_proj', 'model.layers.0.self_attn.k_proj',
                 'model.layers.0.mlp.down_proj', 'model.layers.49.self_attn.o_proj']:
        w = dequant_linear(r, base)
        print('%-44s %s rms %.5f std %.5f range [%.3f, %.3f]' %
              (base, tuple(w.shape), float(w.pow(2).mean().sqrt()), float(w.std()), w.min(), w.max()))
    e = dequant_embedding(r)
    print('embed_tokens %s rms %.5f std %.5f' % (tuple(e.shape), float(e.pow(2).mean().sqrt()), float(e.std())))
