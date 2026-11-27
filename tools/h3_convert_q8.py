#!/usr/bin/env python3
"""
h3_convert_q8.py — Convert Kijai INT8 model → native INT8 binary files.
NO F32 intermediate. Preserves comfy_quant INT8 format with per-row scales.
This is the MAXIMUM SPEED path: INT8 weights stay INT8 in memory.
"""
import json, struct, os, numpy as np

model_path = "D:/1aivoice/WuBuMM/models/Kijai-H3/minimax_h3_fastvideo_vsa_datafree_1300step_4step_int8_convrot.safetensors"
out_dir = "build/h3_q8_weights"
os.makedirs(out_dir, exist_ok=True)

# Load header
with open(model_path, 'rb') as f:
    header_len = struct.unpack('<Q', f.read(8))[0]
    header = json.loads(f.read(header_len))
    data_offset = 8 + header_len

def load_tensor_raw(name):
    """Load tensor as raw bytes, return (numpy_array, dtype_str)."""
    info = header[name]
    dtype_str = info.get('dtype', 'F32')
    dtype_map = {'F32': np.float32, 'F16': np.float16, 'BF16': np.uint16, 'I8': np.int8, 'I32': np.int32}
    dtype = dtype_map.get(dtype_str, np.float32)
    shape = tuple(info['shape'])
    offsets = info['data_offsets']
    with open(model_path, 'rb') as f:
        f.seek(data_offset + offsets[0])
        arr = np.frombuffer(f.read(np.prod(shape) * np.dtype(dtype).itemsize), dtype=dtype).reshape(shape).copy()
    return arr, dtype_str

def bf16_to_f32(arr):
    return (arr.astype(np.uint32) << 16).view(np.float32)

def save_q8(name, w_int8, scale):
    """Save INT8 weight + per-row scale."""
    w_int8.tofile(f"{out_dir}/{name}.i8")
    scale.astype(np.float32).tofile(f"{out_dir}/{name}.scale")

def save_f32(name, arr):
    if arr.dtype == np.uint16:  # BF16
        arr = bf16_to_f32(arr)
    arr.astype(np.float32).tofile(f"{out_dir}/{name}.f32")

H, HEADS, HD, FD, TE = 5376, 56, 128, 14336, 8
IH = HEADS * HD
LAYERS = 50

# Get pruned TE dim
ada_w_raw, _ = load_tensor_raw("blocks.0.adaln_proj.linear.weight")
TE = ada_w_raw.shape[1]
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
inp_x.tofile(f"{out_dir}/inp_x.f32")
temb.tofile(f"{out_dir}/w_temb.f32")
rot_cos.tofile(f"{out_dir}/inp_rot_cos.f32")
rot_sin.tofile(f"{out_dir}/inp_rot_sin.f32")
adaln_idx.tofile(f"{out_dir}/inp_adaln_idx.i32")

# Convert all 50 blocks
for bl in range(LAYERS):
    prefix = f"blocks.{bl}.attn"
    mlp_p = f"blocks.{bl}.mlp"
    ada_p = f"blocks.{bl}.adaln_proj.linear"
    
    # QKV: fused INT8 [3*IH, H] with per-row scale
    qkv_w, _ = load_tensor_raw(f"{prefix}.qkv_proj.weight")
    qkv_s, _ = load_tensor_raw(f"{prefix}.qkv_proj.weight_scale")
    qkv_w = qkv_w.reshape(3*IH, H)
    qkv_s = qkv_s.reshape(3*IH, 1).astype(np.float32)
    
    save_q8(f"block_{bl}_q", qkv_w[0:IH, :], qkv_s[0:IH, 0])
    save_q8(f"block_{bl}_k", qkv_w[IH:2*IH, :], qkv_s[IH:2*IH, 0])
    save_q8(f"block_{bl}_v", qkv_w[2*IH:3*IH, :], qkv_s[2*IH:3*IH, 0])
    
    # Output projection: INT8 [H, IH]
    out_w, _ = load_tensor_raw(f"{prefix}.out_proj.weight")
    out_s, _ = load_tensor_raw(f"{prefix}.out_proj.weight_scale")
    save_q8(f"block_{bl}_out", out_w, out_s.reshape(-1))
    
    # FFN: fc1 is fused gate+up [2*FD, H]
    fc1_w, _ = load_tensor_raw(f"{mlp_p}.fc1.weight")
    fc1_s, _ = load_tensor_raw(f"{mlp_p}.fc1.weight_scale")
    fc1_w = fc1_w.reshape(2*FD, H)
    fc1_s = fc1_s.reshape(2*FD, 1).astype(np.float32)
    
    save_q8(f"block_{bl}_ff1", fc1_w[0:FD, :], fc1_s[0:FD, 0])   # up
    save_q8(f"block_{bl}_ffg", fc1_w[FD:2*FD, :], fc1_s[FD:2*FD, 0])  # gate
    
    # FFN down: INT8 [H, FD]
    ff2_w, _ = load_tensor_raw(f"{mlp_p}.fc2.weight")
    ff2_s, _ = load_tensor_raw(f"{mlp_p}.fc2.weight_scale")
    save_q8(f"block_{bl}_ff2", ff2_w, ff2_s.reshape(-1))
    
    # AdaLN (F16 → F32, small)
    save_f32(f"block_{bl}_adaln_w", load_tensor_raw(f"{ada_p}.weight")[0])
    save_f32(f"block_{bl}_adaln_b", load_tensor_raw(f"{ada_p}.bias")[0])
    
    # Norms (BF16 → F32)
    save_f32(f"block_{bl}_nq_w", load_tensor_raw(f"{prefix}.q_norm.weight")[0])
    save_f32(f"block_{bl}_nk_w", load_tensor_raw(f"{prefix}.k_norm.weight")[0])
    save_f32(f"block_{bl}_norm1_w", load_tensor_raw(f"blocks.{bl}.norm1.weight")[0])
    save_f32(f"blocks.{bl}_norm2_w", load_tensor_raw(f"blocks.{bl}.norm2.weight")[0])
    
    if bl % 10 == 0:
        print(f"Block {bl} converted (INT8)")

# Calculate total size
total_bytes = 0
for f in os.listdir(out_dir):
    total_bytes += os.path.getsize(os.path.join(out_dir, f))
print(f"\nTotal INT8 weight size: {total_bytes/1e9:.2f} GB")
print(f"(vs 74 GB for F32 — {74/(total_bytes/1e9):.1f}× smaller)")
