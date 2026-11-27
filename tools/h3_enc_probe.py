"""h3 enc text — stage 1: prove the NVFP4 (compressed-tensors) dequant is right.

NVFP4 layout in this checkpoint (per tensor):
  <name>.weight        U8   [N, K/2]   two E2M1 values per byte, low nibble = even K
  <name>.weight_scale  F32  [N, K/16]  per-output-channel, per-16-K-block scale
  <name>.weight_scale_2 F32 []         per-tensor scale
w[n,k] = e2m1(nibble) * weight_scale[n, k//16] * weight_scale_2
"""
import json
import struct
import sys

import numpy as np

CK = 'C:/AI_NVMe/pi3/models/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors'

E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                 -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float32)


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

    def u8(self, name):
        info = self.hdr[name]
        return np.frombuffer(self.raw(name), dtype=np.uint8).reshape(info['shape'])

    def f32(self, name):
        info = self.hdr[name]
        shp = info['shape'] or []
        return np.frombuffer(self.raw(name), dtype=np.float32).reshape(shp)


def dequant(r, base):
    q = r.u8(base + '.weight')
    sc = r.f32(base + '.weight_scale')
    s2 = float(r.f32(base + '.weight_scale_2'))
    n, k2 = q.shape
    k = k2 * 2
    lo = E2M1[q & 0x0F]
    hi = E2M1[q >> 4]
    w = np.empty((n, k), dtype=np.float32)
    w[:, 0::2] = lo
    w[:, 1::2] = hi
    if sc.ndim == 1:
        sc = sc[:, None]
    if sc.shape[1] != k // 16:
        print('  !! scale shape %s vs k/16=%d' % (sc.shape, k // 16))
    w *= np.repeat(sc, 16, axis=1)[:, :k]
    w *= s2
    return w


def main():
    r = Reader(CK)
    names = [k for k in r.hdr if k.endswith('.weight')]
    print('quantized weight tensors:', len(names))
    probe = names if len(sys.argv) < 2 else sys.argv[1:]
    for nm in probe:
        base = nm[:-7]
        w = dequant(r, base)
        print('%-52s %s  rms %.5f  std %.5f  min %.4f max %.4f' %
              (base, w.shape, float(np.sqrt((w ** 2).mean())), float(w.std()), w.min(), w.max()))


if __name__ == '__main__':
    main()
