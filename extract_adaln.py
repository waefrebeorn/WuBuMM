
import json, struct, numpy as np, os

ckpt_path = r"D:\code\Wan2GP\ckpts\MiniMax-H3-FL2VA-pruned_rank8_int8_convrot.safetensors"
out_dir = r"C:\Users\eman5\WuBuMM\build\h3_adaln_weights"
os.makedirs(out_dir, exist_ok=True)

with open(ckpt_path, "rb") as f:
    hs = struct.unpack("<Q", f.read(8))[0]
    header = json.loads(f.read(hs))
    data_start = 8 + hs

def extract(name, outname):
    info = header[name]
    offsets = info["data_offsets"]
    with open(ckpt_path, "rb") as f:
        f.seek(data_start + offsets[0])
        raw = f.read(offsets[1] - offsets[0])
    arr = np.frombuffer(raw, dtype=np.float32)
    arr.tofile(os.path.join(out_dir, outname))
    print(f"  {name}: {arr.shape} -> {outname}")

import os

# AdaLN t_table
extract("adaln_t_table", "adaln_t_table.f32")

# Block 0 AdaLN proj
extract("blocks.0.adaln_proj.linear.weight", "adaln_proj_w.f32")
extract("blocks.0.adaln_proj.linear.bias", "adaln_proj_b.f32")

print(f"Done. Files in {out_dir}")
