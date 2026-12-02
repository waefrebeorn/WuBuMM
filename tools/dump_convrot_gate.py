import json, struct, sys
import numpy as np
p = "C:/AI_NVMe/models/h3/minimax_h3_pi2step_i8.safetensors"
name = "blocks.0.attn.out_proj.weight"
scale_name = "blocks.0.attn.out_proj.weight_scale"
rows, k = 64, 7168
with open(p, "rb") as f:
    hl = struct.unpack("<Q", f.read(8))[0]
    hdr = json.loads(f.read(hl))
    def get(nm, dt):
        o, e = hdr[nm]["data_offsets"]
        f.seek(8 + hl + o)
        return np.frombuffer(f.read(e - o), dt)
    w = get(name, np.int8)
    sc = get(scale_name, np.float32)
shape = hdr[name]["shape"]
print("tensor", shape, "scale", hdr[scale_name]["shape"])
wv = w.reshape(shape)[:rows].copy()
sv = sc.reshape(shape[0], -1)[:rows, 0].copy()
wv.tofile("C:/Users/eman5/WuBuMM/build/_cvq.i8")
sv.astype("<f4").tofile("C:/Users/eman5/WuBuMM/build/_cvs.f32")
print("wrote", wv.shape, wv.nbytes, "B and", sv.shape, "scales; i8 range", int(wv.min()), int(wv.max()))
