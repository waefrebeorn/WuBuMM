"""merge_pi3_adapter.py — fold a pi-H3 LoRA adapter into the H3 base checkpoint.

The C engine can apply pi-H3 adapters at load time (H3_PI3_ADAPTER), but it
streams blocks per sampling step, so the rank-64 LoRA merge runs *every step*:
~45 s per block, ~35 min per step. Folding once into a checkpoint makes the
pi-H3 path load at base-checkpoint speed.

Formats (both are Comfy-Org INT8 ConvRot):
  weight        I8  [rows, cols]   quantised *after* the 256-group Hadamard rotation
  weight_scale  F32 [rows, 1]      per-row absmax/127
  comfy_quant   U8  json           {"format":"int8_tensorwise","convrot":true,...}
So: q*scale -> W_rot, un-rotate -> W, W += B@A (f32), rotate -> W_rot', requantise.

Adapter key dialects handled:
  DWD   blocks.N.attn.out_proj / mlp.fc1 / mlp.fc2        (+ final_layer.*)
  plain transformer_blocks.N.attn.to_out.0 / ff.net.0.proj / ff.net.2 (+ norm_out.*)

Usage:
  python tools/merge_pi3_adapter.py <base.safetensors> <adapter.safetensors> <out.safetensors>
"""
import json
import mmap
import os
import struct
import sys

import numpy as np

GROUP = 256


# ---------------------------------------------------------------- safetensors
class ST:
    def __init__(self, path):
        self.path = path
        self.f = open(path, 'rb')
        n = struct.unpack('<Q', self.f.read(8))[0]
        self.header = json.loads(self.f.read(n))
        self.meta = self.header.pop('__metadata__', None)
        self.base = 8 + n
        self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)

    def has(self, name):
        return name in self.header

    def raw(self, name):
        ti = self.header[name]
        s, e = ti['data_offsets']
        return self.mm[self.base + s:self.base + e]

    def np(self, name):
        ti = self.header[name]
        dt = {'F32': np.float32, 'F16': np.float16, 'BF16': np.uint16,
              'I8': np.int8, 'U8': np.uint8}.get(ti['dtype'])
        if dt is None:
            raise ValueError('%s dtype %s' % (name, ti['dtype']))
        a = np.frombuffer(self.raw(name), dtype=dt)
        if ti['dtype'] == 'BF16':
            a = (a.astype(np.uint32) << 16).view(np.float32)
        return a.reshape(ti['shape'])

    def f32(self, name):
        return self.np(name).astype(np.float32)

    def close(self):
        self.mm.close()
        self.f.close()


# ---------------------------------------------------------------- convrot
def hadamard256(x):
    """In-place x @ H(256) on the last axis, matching src/wubumm_convrot.c.

    H = h4 (x) h4 (x) h4 (x) h4 / 16: four radix-4 butterfly stages with
    strides 64, 16, 4, 1 and a 0.5 factor each. Chunked over rows so the
    per-stage temporaries stay cache-resident (a 5376x14336 matrix is 300 MB
    and naive whole-matrix staging thrashes).
    """
    cols = x.shape[-1]
    v = x.reshape(-1, cols)
    n = v.shape[0]
    CH = 256
    for r0 in range(0, n, CH):
        r1 = min(n, r0 + CH)
        m = r1 - r0
        b = v[r0:r1].reshape(m, cols // GROUP, GROUP)
        for st in (64, 16, 4, 1):
            p = b.reshape(m, cols // GROUP, GROUP // (4 * st), 4, st)
            t0 = p[..., 0, :].copy(); t1 = p[..., 1, :].copy()
            t2 = p[..., 2, :].copy(); t3 = p[..., 3, :].copy()
            p[..., 0, :] = 0.5 * (t0 + t1 + t2 - t3)
            p[..., 1, :] = 0.5 * (t0 + t1 - t2 + t3)
            p[..., 2, :] = 0.5 * (t0 - t1 + t2 + t3)
            p[..., 3, :] = 0.5 * (-t0 + t1 + t2 + t3)
    return x


def dequant(base, name, rows, cols):
    q = base.np(name).astype(np.float32)
    stem = name[:-len('.weight')] if name.endswith('.weight') else name
    s = base.np(stem + '.weight_scale').astype(np.float32).reshape(rows, 1)
    w = q * s
    w = hadamard256(w)          # H is its own inverse: un-rotate
    return w


def quant_rot(w):
    """World -> stored (rotated) int8 + per-row scale."""
    wr = hadamard256(w)   # in place
    s = np.abs(wr).max(axis=1) / 127.0
    s[s == 0] = 1.0
    q = np.clip(np.rint(wr / s[:, None]), -127, 127).astype(np.int8)
    return q, s.astype(np.float32)


# ---------------------------------------------------------------- adapter map
LORA_TARGETS = {
    'attn.out_proj': ('transformer_blocks.%d.attn.to_out.0', 'blocks.%d.attn.out_proj'),
    'mlp.fc1': ('transformer_blocks.%d.ff.net.0.proj', 'blocks.%d.mlp.fc1'),
    'mlp.fc2': ('transformer_blocks.%d.ff.net.2', 'blocks.%d.mlp.fc2'),
}

FINAL_MAP = {
    'final_layer.video_out.weight': ('proj_out.weight',),
    'final_layer.video_out.bias': ('proj_out.bias',),
    'final_layer.audio_out.weight': ('audio_proj_out.weight',),
    'final_layer.audio_out.bias': ('audio_proj_out.bias',),
    'final_layer.norm.weight': ('norm_out.norm.weight',),
    'final_layer.adaln_proj.linear.weight': ('norm_out.linear.weight',),
    'final_layer.adaln_proj.linear.bias': ('norm_out.linear.bias',),
}


def adapter_key(ad, cands):
    for c in cands:
        if ad.has(c + '.lora_A.weight'):
            return c
    return None


def adapter_tensor(ad, cands):
    for c in cands:
        if ad.has(c):
            return c
    return None


def main():
    if len(sys.argv) < 4:
        print(__doc__)
        return 1
    base = ST(sys.argv[1])
    ad = ST(sys.argv[2])
    out_path = sys.argv[3]

    replaced = {}
    # ---- 1. LoRA merges
    for bi in range(50):
        for kind, (plain, dwd) in LORA_TARGETS.items():
            # which base tensor does this block use?
            if kind == 'attn.out_proj':
                base_name, rows, cols = 'blocks.%d.attn.out_proj.weight' % bi, 5376, 7168
            elif kind == 'mlp.fc1':
                base_name, rows, cols = 'blocks.%d.mlp.fc1.weight' % bi, 28672, 5376
            else:
                base_name, rows, cols = 'blocks.%d.mlp.fc2.weight' % bi, 5376, 14336
            cands = [plain % bi, dwd % bi]
            src = adapter_key(ad, cands)
            if src is None:
                continue
            a = ad.f32(src + '.lora_A.weight')   # [64, in]
            b = ad.f32(src + '.lora_B.weight')   # [out, 64]
            if a.shape != (64, cols) or b.shape != (rows, 64):
                print('  shape mismatch %s A%s B%s' % (src, a.shape, b.shape))
                continue

            replaced[base_name] = (src, rows, cols)

    print('LoRA targets: %d matrices' % len(replaced))

    # ---- 2. straight overrides (AdaLN tables, final layer)
    overrides = {}   # dst name -> resolved adapter name (arrays, not raw bytes)
    for bi in range(50):
        for sub in ('adaln_proj.linear.weight', 'adaln_proj.linear.bias'):
            c = adapter_tensor(ad, ['transformer_blocks.%d.%s' % (bi, sub), 'blocks.%d.%s' % (bi, sub)])
            if c:
                overrides['blocks.%d.%s' % (bi, sub)] = c
    for dst, cands in FINAL_MAP.items():
        c = adapter_tensor(ad, list(cands))
        if c:
            overrides[dst] = c
    print('overrides: %d tensors' % len(overrides))

    # ---- 3. write (streamed: the base is ~21 GB, so nothing is buffered)
    plan = []          # (name, dtype, shape, kind)
    for name, ti in base.header.items():
        if name.endswith('.weight_scale') and name[:-len('.weight_scale')] in replaced:
            continue
        plan.append((name, ti['dtype'], ti['shape'], 'replaced' if name in replaced else
                     ('override' if name in overrides else 'copy')))
        if name in replaced:
            plan.append((name + '.weight_scale', 'F32', [ti['shape'][0], 1], 'scale'))

    npdt = {'F32': np.float32, 'F16': np.float16, 'BF16': np.uint16,
            'I8': np.int8, 'U8': np.uint8}
    header = {}
    off = 0
    for name, dt, shape, kind in plan:
        nb = int(np.prod(shape)) * np.dtype(npdt[dt]).itemsize
        header[name] = {'dtype': dt, 'shape': list(shape), 'data_offsets': [off, off + nb]}
        off += nb

    hdr = dict(header)
    if base.meta:
        hdr['__metadata__'] = base.meta
    hjson = json.dumps(hdr, separators=(',', ':')).encode()
    hjson += b' ' * ((8 - len(hjson) % 8) % 8)

    tmp = out_path + '.tmp'
    written = 0
    scales = {}
    with open(tmp, 'wb') as f:
        f.write(struct.pack('<Q', len(hjson)))
        f.write(hjson)
        for name, dt, shape, kind in plan:
            if kind == 'replaced':
                src, rows, cols = replaced[name]
                a = ad.f32(src + '.lora_A.weight')
                b = ad.f32(src + '.lora_B.weight')
                w = dequant(base, name, rows, cols)
                for r0 in range(0, rows, 1024):
                    r1 = min(rows, r0 + 1024)
                    w[r0:r1] += b[r0:r1] @ a
                q, sc = quant_rot(w)
                scales[name] = sc
                data = q.tobytes()
                print('  wrote %-34s rms %.5f' % (name, float(np.sqrt((w ** 2).mean()))), flush=True)
                del w, q
            elif kind == 'scale':
                data = scales[name[:-len('.weight_scale')]].tobytes()
            elif kind == 'override':
                arr = ad.np(overrides[name]).astype(np.float32).reshape(shape)
                if dt == 'F32':
                    data = arr.astype(np.float32).tobytes()
                elif dt == 'F16':
                    data = arr.astype(np.float16).tobytes()
                elif dt == 'BF16':
                    data = (arr.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16).tobytes()
                else:
                    print('  WARN: override %s has non-float base dtype %s' % (name, dt))
                    data = base.raw(name)
            else:
                data = base.raw(name)
            f.write(data)
            written += len(data)
            if written and written % (2 << 30) < len(data):
                print('  ... %.1f / %.1f GB' % (written / 2**30, off / 2**30), flush=True)
    os.replace(tmp, out_path)
    sz = os.path.getsize(out_path)
    print('wrote %s (%.2f GB, %d tensors)' % (out_path, sz / 2**30, len(header)))
    base.close(); ad.close()
    return 0


if __name__ == '__main__':
    sys.exit(main())
