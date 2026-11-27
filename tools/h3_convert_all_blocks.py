#!/usr/bin/env python3
"""
h3_convert_all_blocks.py — Convert ALL 50 blocks from Kijai model to C11 format.
"""
import json, struct, os, numpy as np

model_path = "D:/1aivoice/WuBuMM/models/Kijai-H3/minimax_h3_fastvideo_vsa_datafree_1300step_4step_int8_convrot.safetensors"
out_dir = "build/h3_test_block"
os.makedirs(out_dir, exist_ok=True)

# Load header
with open(model_path, 'rb') as f:
    header_len = struct.unpack('<Q', f.read(8))[0]
    header = json.loads(f.read(header_len))
    data_offset = 8 + header_len

def load_tensor(name):
    info = header[name]
    dtype_str = info.get('dtype', 'F32')
    dtype_map = {'F32': np.float32, 'F16': np.float16, 'BF16': np.uint16, 'I8': np.int8, 'I32': np.int32}
    dtype = dtype_map.get(dtype_str, np.float32)
    shape = tuple(info['shape'])
    offsets = info['data_offsets']
    with open(model_path, 'rb') as f:
        f.seek(data_offset + offsets[0])
        arr = np.frombuffer(f.read(np.prod(shape) * np.dtype(dtype).itemsize), dtype=dtype).reshape(shape).copy()
    if dtype_str == 'BF16':
        arr = (arr.astype(np.uint32) << 16).view(np.float32)
    else:
        arr = arr.astype(np.float32)
    return arr

def dequant_comfy(w_name, s_name=None):
    w = load_tensor(w_name)
    if w.dtype == np.int8 or (w.dtype == np.float32 and s_name):
        s = load_tensor(s_name) if s_name else None
        if s is not None:
            while s.ndim < w.ndim:
                s = s[..., None]
            return w.astype(np.float32) * s.astype(np.float32)
    return w.astype(np.float32)

H, HEADS, HD, FD = 5376, 56, 128, 14336
IH = HEADS * HD
MOD = 3
LAYERS = 50

# Get pruned TE dim from adaln
ada_w_0 = load_tensor("blocks.0.adaln_proj.linear.weight")
TE = ada_w_0.shape[1]
print(f"Pruned TE dim: {TE}")

# Generate test input
np.random.seed(42)
SEQ = 4
inp_x = (np.random.randn(SEQ, H) * 0.1).astype(np.float32)
temb = (np.random.randn(TE) * 0.1).astype(np.float32)

# Rotary
ROPE_FREQ = 16
ROT_DIM = 2 * 3 * ROPE_FREQ
invf = 1.0 / (10000.0 ** (np.arange(0, 2*ROPE_FREQ, 2, dtype=np.float32) / (2*ROPE_FREQ)))
pos = np.zeros((SEQ, 3), dtype=np.float32)
for s in range(SEQ):
    pos[s] = [float(s), 0.0, 0.0]
fr = (pos[:, 0:1] * invf[None, None, :])
for c in range(1, 3):
    fr = np.concatenate([fr, (pos[:, c:c+1] * invf[None, None, :])], axis=1)
fr = fr.reshape(SEQ, 3*ROPE_FREQ)
fr2 = np.concatenate([fr, fr], axis=-1)
rot_cos = np.cos(fr2).astype(np.float32)
rot_sin = np.sin(fr2).astype(np.float32)
adaln_idx = np.zeros(SEQ, dtype=np.int32)

# Save test inputs
inp_x.tofile(f"{out_dir}/inp_x.bin")
temb.tofile(f"{out_dir}/w_temb.bin")
rot_cos.tofile(f"{out_dir}/inp_rot_cos.bin")
rot_sin.tofile(f"{out_dir}/inp_rot_sin.bin")
adaln_idx.tofile(f"{out_dir}/inp_adaln_idx.bin")

# Convert all 50 blocks
for bl in range(LAYERS):
    prefix = f"blocks.{bl}.attn"
    mlp_p = f"blocks.{bl}.mlp"
    ada_p = f"blocks.{bl}.adaln_proj.linear"
    
    # QKV
    qkv = dequant_comfy(f"{prefix}.qkv_proj.weight", f"{prefix}.qkv_proj.weight_scale").reshape(3*IH, H)
    qkv[0:IH, :].tofile(f"{out_dir}/block_{bl}_to_q.bin")
    qkv[IH:2*IH, :].tofile(f"{out_dir}/block_{bl}_to_k.bin")
    qkv[2*IH:3*IH, :].tofile(f"{out_dir}/block_{bl}_to_v.bin")
    
    # Output
    dequant_comfy(f"{prefix}.out_proj.weight", f"{prefix}.out_proj.weight_scale").tofile(
        f"{out_dir}/block_{bl}_to_out.bin")
    
    # FFN (fused gate+up)
    fc1 = dequant_comfy(f"{mlp_p}.fc1.weight", f"{mlp_p}.fc1.weight_scale")
    fc1[0:FD, :].tofile(f"{out_dir}/block_{bl}_ff1.bin")
    fc1[FD:2*FD, :].tofile(f"{out_dir}/block_{bl}_ffg.bin")
    dequant_comfy(f"{mlp_p}.fc2.weight", f"{mlp_p}.fc2.weight_scale").tofile(
        f"{out_dir}/block_{bl}_ff2.bin")
    
    # AdaLN
    load_tensor(f"{ada_p}.weight").tofile(f"{out_dir}/block_{bl}_adaln_w.bin")
    load_tensor(f"{ada_p}.bias").tofile(f"{out_dir}/block_{bl}_adaln_b.bin")
    
    # Norms
    load_tensor(f"{prefix}.q_norm.weight").tofile(f"{out_dir}/block_{bl}_nq_w.bin")
    load_tensor(f"{prefix}.k_norm.weight").tofile(f"{out_dir}/block_{bl}_nk_w.bin")
    load_tensor(f"blocks.{bl}.norm1.weight").tofile(f"{out_dir}/block_{bl}_norm1_w.bin")
    load_tensor(f"blocks.{bl}.norm2.weight").tofile(f"{out_dir}/block_{bl}_norm2_w.bin")
    
    if bl % 10 == 0:
        print(f"Block {bl} converted")

print(f"\nAll {LAYERS} blocks converted to {out_dir}/")
print(f"Build C test: gcc -O2 -I src tools/h3_full_model_test.c -o build/h3_full_test.exe -lm -fopenmp")
