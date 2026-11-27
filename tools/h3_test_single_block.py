#!/usr/bin/env python3
"""
h3_test_single_block.py — Test loading and running a single H3 block in C11.
Converts block 0 from Kijai model → binary → loads in C → runs forward → compares.
"""
import numpy as np
import struct
import json
import os
import subprocess

BUILD = "build"
WEIGHT_DIR = "build/h3_test_block"
os.makedirs(WEIGHT_DIR, exist_ok=True)
os.makedirs(f"{BUILD}/h3ref", exist_ok=True)

H = 5376
HEADS = 56
HD = 128
IH = HEADS * HD  # 7168
FD = 14336
TE = 2688
SEQ = 4
MOD = 3
ROPE_FREQ = 16
ROT_DIM = 2 * 3 * ROPE_FREQ  # 96

def load_safetensors_mmap(path):
    """Memory-map safetensors, return dict of name -> numpy array."""
    import mmap
    with open(path, 'rb') as f:
        header_len = struct.unpack('<Q', f.read(8))[0]
        header = json.loads(f.read(header_len))
        data_offset = 8 + header_len
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    
    tensors = {}
    for name, info in header.items():
        if name == '__metadata__':
            continue
        dtype_map = {
            'F32': np.float32, 'F16': np.float16, 'BF16': np.uint16,
            'I8': np.int8, 'I32': np.int32,
        }
        dtype = dtype_map.get(info.get('dtype', 'F32'), np.float32)
        shape = tuple(info['shape'])
        offsets = info['data_offsets']
        arr = np.ndarray(shape, dtype=dtype, buffer=mm, offset=data_offset + offsets[0])
        tensors[name] = arr.copy()  # Copy to allow writes
    return tensors

def dequant_comfy(weight, weight_scale):
    """Dequantize comfy_quant int8 → float32."""
    if weight_scale is None:
        return weight.astype(np.float32)
    w = weight.astype(np.float32)
    if weight_scale.ndim == 1:
        return w * weight_scale[:, None].astype(np.float32)
    else:
        num_groups = weight_scale.shape[1]
        group_size = w.shape[1] // num_groups
        for g in range(num_groups):
            s = g * group_size
            e = s + group_size
            w[:, s:e] *= weight_scale[:, g:g+1].astype(np.float32)
        return w

def stable_silu(x):
    x = np.clip(x, -500, 500)
    return x / (1.0 + np.exp(-x))

def save_bin(name, arr):
    path = f"{WEIGHT_DIR}/{name}.bin"
    arr.astype(np.float32).tofile(path)
    return path

def wbin(name, arr):
    """Save to h3ref for C test harness."""
    path = f"{BUILD}/h3ref/{name}.bin"
    if arr.dtype == np.int32:
        arr.astype(np.int32).tofile(path)
    else:
        arr.astype(np.float32).tofile(path)

# Load model
model_path = "D:/1aivoice/WuBuMM/models/Kijai-H3/minimax_h3_fastvideo_vsa_datafree_1300step_4step_int8_convrot.safetensors"
print(f"Loading {model_path}...")
tensors = load_safetensors_mmap(model_path)
print(f"  {len(tensors)} tensors loaded")

# Extract block 0
bl = 0
prefix = f"blocks.{bl}.attn"
mlp_p = f"blocks.{bl}.mlp"
ada_p = f"blocks.{bl}.adaln_proj.linear"

# QKV
qkv_w = tensors[f"{prefix}.qkv_proj.weight"].astype(np.float32)
if f"{prefix}.qkv_proj.weight_scale" in tensors:
    qkv_w = dequant_comfy(tensors[f"{prefix}.qkv_proj.weight"], tensors[f"{prefix}.qkv_proj.weight_scale"])
qkv_w = qkv_w.astype(np.float32)

# Split QKV: [3*IH, H] → 3 × [IH, H]
to_q = qkv_w[0:IH, :].copy()
to_k = qkv_w[IH:2*IH, :].copy()
to_v = qkv_w[2*IH:3*IH, :].copy()

# Output
out_w = tensors[f"{prefix}.out_proj.weight"].astype(np.float32)
if f"{prefix}.out_proj.weight_scale" in tensors:
    out_w = dequant_comfy(tensors[f"{prefix}.out_proj.weight"], tensors[f"{prefix}.out_proj.weight_scale"])
out_w = out_w.astype(np.float32)  # [H, IH]

# FFN: fc1 is FUSED gate+up [2*FD, H] → split into ff1[FD,H] and ffg[FD,H]
ff1_raw = tensors[f"{mlp_p}.fc1.weight"].astype(np.float32)
if f"{mlp_p}.fc1.weight_scale" in tensors:
    ff1_raw = dequant_comfy(tensors[f"{mlp_p}.fc1.weight"], tensors[f"{mlp_p}.fc1.weight_scale"])
ff1_raw = ff1_raw.astype(np.float32)  # [2*FD, H]
# Split: first FD rows = up (ff1), second FD rows = gate (ffg)
ff1_w = ff1_raw[0:FD, :].copy()      # [FD, H] = up projection
ffg_w = ff1_raw[FD:2*FD, :].copy()   # [FD, H] = gate projection (fused in fc1)

ff2_w = tensors[f"{mlp_p}.fc2.weight"].astype(np.float32)
if f"{mlp_p}.fc2.weight_scale" in tensors:
    ff2_w = dequant_comfy(tensors[f"{mlp_p}.fc2.weight"], tensors[f"{mlp_p}.fc2.weight_scale"])
ff2_w = ff2_w.astype(np.float32)  # [H, FD]

# AdaLN (pruned model uses small te_dim)
ada_w_raw = tensors[f"{ada_p}.weight"].astype(np.float32)
ada_b = tensors[f"{ada_p}.bias"].astype(np.float32)    # [6*MOD*H]
# Pruned model: ada_w shape is [96768, 8] not [96768, 2688]
pruned_te_dim = ada_w_raw.shape[1]
ada_w = ada_w_raw  # Use actual shape
print(f"  AdaLN pruned te_dim: {pruned_te_dim} (vs full 2688)")
TE = pruned_te_dim  # Override for this block

# Norms
nq_w = tensors.get(f"{prefix}.q_norm.weight", np.ones(HD, dtype=np.float32)).astype(np.float32)
nk_w = tensors.get(f"{prefix}.k_norm.weight", np.ones(HD, dtype=np.float32)).astype(np.float32)
n1w = tensors.get(f"blocks.{bl}.norm1.weight", np.ones(H, dtype=np.float32)).astype(np.float32)
n2w = tensors.get(f"blocks.{bl}.norm2.weight", np.ones(H, dtype=np.float32)).astype(np.float32)

print(f"Block 0 weights extracted:")
print(f"  to_q: {to_q.shape}, to_k: {to_k.shape}, to_v: {to_v.shape}")
print(f"  to_out: {out_w.shape}")
print(f"  ff1: {ff1_w.shape}, ff2: {ff2_w.shape}, ffg: {ffg_w.shape}")
print(f"  ada_w: {ada_w.shape}, ada_b: {ada_b.shape}")

# Save to binary
save_bin("w_to_q", to_q)
save_bin("w_to_k", to_k)
save_bin("w_to_v", to_v)
save_bin("w_to_out", out_w)
save_bin("w_nq_w", nq_w)
save_bin("w_nk_w", nk_w)
save_bin("w_ff1", ff1_w)
save_bin("w_ff2", ff2_w)
save_bin("w_ffg", ffg_w)
save_bin("w_ada_w", ada_w)
save_bin("w_ada_b", ada_b)
save_bin("w_n1w", n1w)
save_bin("w_n2w", n2w)

# Generate test input
rng = np.random.RandomState(42)
inp_x = rng.randn(SEQ, H).astype(np.float32) * 0.1
temb = rng.randn(TE).astype(np.float32) * 0.1

# Rotary
invf = 1.0 / (10000.0 ** (np.arange(0, 2*ROPE_FREQ, 2, dtype=np.float32) / (2*ROPE_FREQ)))
pos = np.zeros((SEQ, 3), dtype=np.float32)
for s in range(SEQ):
    pos[s] = [float(s), 0.0, 0.0]
fr = pos[:, 0:1] * invf[None, None, :]
for c in range(1, 3):
    fr = np.concatenate([fr, pos[:, c:c+1] * invf[None, None, :]], axis=1)
fr = fr.reshape(SEQ, 3 * ROPE_FREQ)
fr2 = np.concatenate([fr, fr], axis=-1)
rot_cos = np.cos(fr2).astype(np.float32)
rot_sin = np.sin(fr2).astype(np.float32)

# AdaLN indices (all video = tag 0)
adaln_idx = np.zeros(SEQ, dtype=np.int32)

# Save test inputs
save_bin("inp_x", inp_x)
save_bin("w_temb", temb)
save_bin("inp_rot_cos", rot_cos)
save_bin("inp_rot_sin", rot_sin)

# Also save to h3ref for C harness
wbin("w_to_q", to_q)
wbin("w_to_k", to_k)
wbin("w_to_v", to_v)
wbin("w_to_out", out_w)
wbin("w_nq_w", nq_w)
wbin("w_nk_w", nk_w)
wbin("w_ff1", ff1_w)
wbin("w_ff2", ff2_w)
wbin("w_ffg", ffg_w)
wbin("w_ada_w", ada_w)
wbin("w_ada_b", ada_b)
wbin("w_n1w", n1w)
wbin("w_n2w", n2w)
wbin("inp_x", inp_x)
wbin("w_temb", temb)
wbin("inp_rot_cos", rot_cos)
wbin("inp_rot_sin", rot_sin)
wbin("inp_adaln_idx", adaln_idx)

print(f"\nAll weights saved to {WEIGHT_DIR}/")
print(f"Test inputs saved to {BUILD}/h3ref/")

# Run Python reference
print("\nRunning Python reference...")
st = stable_silu(temb)
adaln = np.zeros(6 * MOD * H, dtype=np.float32)
for i in range(6 * MOD * H):
    adaln[i] = ada_b[i] + np.dot(ada_w[i], st)

x_out = inp_x.copy()
res = inp_x.copy()

for s in range(SEQ):
    idx = adaln_idx[s]
    smsa = adaln[idx * 6 * H : idx * 6 * H + H]
    gmsa = adaln[idx * 6 * H + H : idx * 6 * H + 2 * H]
    
    # AdaLN for attention
    xi = x_out[s]
    norm1_x = n1w * xi  # simplified (no RMSNorm for test)
    shifted = norm1_x * (1.0 + gmsa) + smsa
    
    # QKV
    q = to_q @ shifted
    k = to_k @ shifted
    v = to_v @ shifted
    
    # Attention (simplified — no rotary for test)
    qh = q.reshape(HEADS, HD)
    kh = k.reshape(HEADS, HD)
    vh = v.reshape(HEADS, HD)
    
    scores = qh @ kh.T / np.sqrt(HD)
    attn = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
    attn = attn / attn.sum(axis=-1, keepdims=True)
    attn_out = (attn @ vh).reshape(IH)
    
    # Output projection
    out = out_w @ attn_out
    res[s] += out  # gate=1 for simplicity

# Save Python reference output
wbin("y_py", res)
print(f"Python reference output saved. Shape: {res.shape}")
print(f"First 8 values: {res[0, :8]}")
print("\nNow build and run C test:")
print(f"  gcc -O2 -I src tools/compare/c_h3_load_and_run2.c src/wubumm_h3block.c src/wubumm_matmul.c src/wubumm_rmsnorm.c src/wubumm_folded.c src/wubumm_nf4.c -o build/h3_c_block_real.exe -lm")
print(f"  ./build/h3_c_block_real.exe")
