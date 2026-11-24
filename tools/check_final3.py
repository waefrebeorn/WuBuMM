"""check_final3.py — verify the engine's new FinalLayer against the reference math.

Reads the checkpoint's final-layer tensors directly from the safetensors bytes
(the BF16/F16 tensors make the torch safetensors path segfault in this venv),
recomputes the reference velocity for the engine's own `vulkan_final_x.bin`
readback, and prints rms/mean next to the engine's numbers.
"""
import json
import struct

import numpy as np

CK = 'C:/AI_NVMe/pi3/models/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors'
H = 5376


def load_raw():
    with open(CK, 'rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]
        hdr = json.loads(f.read(n))
        base = 8 + n
        out = {}
        for k, v in hdr.items():
            if k == '__metadata__':
                continue
            a, b = v['data_offsets']
            f.seek(base + a)
            buf = f.read(b - a)
            out[k] = (v['dtype'], v['shape'], buf)
        return out


def to_f32(dtype, shape, buf):
    if dtype == 'F32':
        return np.frombuffer(buf, dtype=np.float32).reshape(shape).copy()
    if dtype == 'F16':
        return np.frombuffer(buf, dtype=np.float16).reshape(shape).astype(np.float32)
    if dtype == 'BF16':
        u = np.frombuffer(buf, dtype=np.uint16).reshape(shape).astype(np.uint32)
        return (u << 16).view(np.float32).copy()
    raise ValueError(dtype)


T = load_raw()
nw = to_f32(*T['final_layer.norm.weight'])
aw = to_f32(*T['final_layer.adaln_proj.linear.weight'])
ab = to_f32(*T['final_layer.adaln_proj.linear.bias'])
wo = to_f32(*T['final_layer.video_out.weight'])
bo = to_f32(*T['final_layer.video_out.bias'])
print('norm w rms %.4f | video_out w rms %.4f | adaln w rms %.4f'
      % (np.sqrt((nw ** 2).mean()), np.sqrt((wo ** 2).mean()), np.sqrt((aw ** 2).mean())))

emb = np.fromfile('build/vulkan_final_emb.bin', dtype=np.float32)
p = ab + aw @ emb
print('final adaln: shift[0]=%.4f scale[0]=%.4f | (1+scale) mean %.4f | shift rms %.3f'
      % (p[0], p[H], (1.0 + p[H:]).mean(), np.sqrt((p[:H] ** 2).mean())))

x = np.fromfile('build/vulkan_final_x.bin', dtype=np.float32).reshape(-1, H)
xv = x[-784:]
ss = (xv.astype(np.float64) ** 2).mean(1, keepdims=True).astype(np.float32)
h = xv / np.sqrt(ss + 1e-5) * nw * (1.0 + p[H:]) + p[:H]
v = h.astype(np.float64) @ wo.astype(np.float64).T + bo
print('REFERENCE velocity: rms %.5f mean %.5f  (engine: rms 0.64878 mean 0.10739)'
      % (np.sqrt((v ** 2).mean()), v.mean()))
