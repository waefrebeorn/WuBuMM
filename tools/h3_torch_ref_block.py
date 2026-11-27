#!/usr/bin/env python3
"""
h3_torch_ref_block.py — Run H3 block 0 from Kijai model, dump reference output.
Handles: int8 comfy_quant, BF16 norms, fused QKV, fused gate+up, pruned AdaLN.
"""
import json, struct, os, mmap, numpy as np

BUILD = "build"
REF_DIR = "build/h3ref"
os.makedirs(REF_DIR, exist_ok=True)

model_path = "D:/1aivoice/WuBuMM/models/Kijai-H3/minimax_h3_fastvideo_vsa_datafree_1300step_4step_int8_convrot.safetensors"

# Memory-map load
print(f"Loading {model_path}...")
mm = None
with open(model_path, 'rb') as f:
    header_len = struct.unpack('<Q', f.read(8))[0]
    header = json.loads(f.read(header_len))
    data_offset = 8 + header_len
    mm = mmap.mmap(f.leneno(), 0, access=mmap.ACCESS_READ) if hasattr(f, 'leneno') else None

# Fallback: read into RAM with numpy
with open(model_path, 'rb') as f:
    header_len = struct.unpack('<Q', f.read(8))[0]
    header = json.loads(f.read(header_len))
    data_offset = 8 + header_len

def load_tensor(name):
    """Load a single tensor by name, return as float32."""
    info = header[name]
    dtype_str = info.get('dtype', 'F32')
    dtype_map = {'F32': np.float32, 'F16': np.float16, 'BF16': np.uint16, 'I8': np.int8, 'I32': np.int32}
    dtype = dtype_map.get(dtype_str, np.float32)
    shape = tuple(info['shape'])
    offsets = info['data_offsets']
    with open(model_path, 'rb') as f:
        f.seek(data_offset + offsets[0])
        arr = np.frombuffer(f.read(np.prod(shape) * np.dtype(dtype).itemsize), dtype=dtype).reshape(shape).copy()
    
    # Convert to float32
    if dtype_str == 'BF16':
        arr = (arr.astype(np.uint32) << 16).view(np.float32)
    elif dtype_str == 'F16':
        arr = arr.astype(np.float32)  # numpy handles float16→float32
    else:
        arr = arr.astype(np.float32)
    return arr

def dequant_comfy(w_name, s_name=None):
    """Dequantize comfy_quant weight."""
    w = load_tensor(w_name)
    if w.dtype == np.int8:
        s = load_tensor(s_name) if s_name else None
        if s is not None:
            while s.ndim < w.ndim:
                s = s[..., None]
            return w.astype(np.float32) * s.astype(np.float32)
    elif w.dtype == np.uint16:
        return bf16_to_f32(w)
    return w.astype(np.float32)

print("Loading block 0 weights...")
H, HEADS, HD, FD = 5376, 56, 128, 14336
IH = HEADS * HD  # 7168
MOD = 3

# QKV (fused)
qkv = dequant_comfy("blocks.0.attn.qkv_proj.weight", "blocks.0.attn.qkv_proj.weight_scale")
qkv = qkv.reshape(3*IH, H)
to_q = qkv[0:IH, :].copy()
to_k = qkv[IH:2*IH, :].copy()
to_v = qkv[2*IH:3*IH, :].copy()

# Output projection
out_w = dequant_comfy("blocks.0.attn.out_proj.weight", "blocks.0.attn.out_proj.weight_scale")

# FFN (fused gate+up)
fc1 = dequant_comfy("blocks.0.mlp.fc1.weight", "blocks.0.mlp.fc1.weight_scale")
ff1_w = fc1[0:FD, :].copy()     # up
ffg_w = fc1[FD:2*FD, :].copy()  # gate

ff2_w = dequant_comfy("blocks.0.mlp.fc2.weight", "blocks.0.mlp.fc2.weight_scale")

# AdaLN
ada_w = load_tensor("blocks.0.adaln_proj.linear.weight")
ada_b = load_tensor("blocks.0.adaln_proj.linear.bias")
pruned_te = ada_w.shape[1]
print(f"  Pruned AdaLN te_dim: {pruned_te}")

# Norms (BF16)
nq_w = load_tensor("blocks.0.attn.q_norm.weight")
nk_w = load_tensor("blocks.0.attn.k_norm.weight")
n1w = load_tensor("blocks.0.norm1.weight")
n2w = load_tensor("blocks.0.norm2.weight")

# Gate compress (pruned model specific)
gate_compress_w = dequant_comfy("blocks.0.attn.to_gate_compress.weight", "blocks.0.attn.to_gate_compress.weight_scale")
print(f"  gate_compress: {gate_compress_w.shape}")

print(f"\nWeight shapes:")
print(f"  to_q: {to_q.shape}, to_k: {to_k.shape}, to_v: {to_v.shape}")
print(f"  to_out: {out_w.shape}")
print(f"  ff1: {ff1_w.shape}, ff2: {ff2_w.shape}, ffg: {ffg_w.shape}")
print(f"  ada_w: {ada_w.shape}, ada_b: {ada_b.shape}")

# Generate test input
np.random.seed(42)
SEQ = 4
inp_x = (np.random.randn(SEQ, H) * 0.1).astype(np.float32)
temb = (np.random.randn(pruned_te) * 0.1).astype(np.float32)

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

# AdaLN indices
adaln_idx = np.zeros(SEQ, dtype=np.int32)

# Run forward (matching C11 implementation)
def stable_silu(x):
    return x / (1.0 + np.exp(-np.clip(x, -500, 500)))

def rms_norm(x, w):
    rms = np.sqrt(np.mean(x**2) + 1e-5)
    return x / rms * w

print("\nRunning forward...")

# AdaLN projection
silu_temb = stable_silu(temb)
adaln = ada_b + (ada_w @ silu_temb)  # [6*MOD*H]

x = inp_x.copy()

for s in range(SEQ):
    idx = adaln_idx[s]
    base = idx * 6 * H
    
    smsa  = adaln[base:base+H]
    gmsa  = adaln[base+H:base+2*H]
    gatesa = adaln[base+2*H:base+3*H]
    smlp  = adaln[base+3*H:base+4*H]
    gmlp  = adaln[base+4*H:base+5*H]
    gate_mlp = adaln[base+5*H:base+6*H]
    
    # Attention branch
    norm1_x = rms_norm(x[s], n1w)
    shifted = norm1_x * (1.0 + gmsa) + smsa
    
    # QKV
    q = to_q @ shifted
    k = to_k @ shifted
    v = to_v @ shifted
    
    # Multi-head attention
    qh = q.reshape(HEADS, HD)
    kh = k.reshape(HEADS, HD)
    vh = v.reshape(HEADS, HD)
    
    # RoPE
    def apply_rope(qk, cos_s, sin_s):
        d = qk.shape[-1]
        rot_d = min(cos_s.shape[-1], d)
        half = rot_d // 2
        qk_rot = qk[..., :rot_d]
        qk1 = qk_rot[..., :half]
        qk2 = qk_rot[..., half:]
        rotated = np.concatenate([qk1 * cos_s[:half] - qk2 * sin_s[:half],
                                  qk1 * sin_s[:half] + qk2 * cos_s[:half]], axis=-1)
        return np.concatenate([rotated, qk[..., rot_d:]], axis=-1)
    
    qh = apply_rope(qh, rot_cos[s], rot_sin[s])
    kh = apply_rope(kh, rot_cos[s], rot_sin[s])
    
    # QK norm
    qh = rms_norm(qh, nq_w)
    kh = rms_norm(kh, nk_w)
    
    # Attention
    scores = qh @ kh.T / np.sqrt(HD)
    scores = scores - np.max(scores)
    attn = np.exp(scores)
    attn = attn / attn.sum(axis=-1, keepdims=True)
    attn_out = (attn @ vh).reshape(IH)
    
    # Output projection (no gate_compress in C11 block)
    out = out_w @ attn_out
    x[s] = x[s] + gatesa * out
    
    # FFN branch
    norm2_x = rms_norm(x[s], n2w)
    shifted2 = norm2_x * (1.0 + gmlp) + smlp
    
    up = ff1_w @ shifted2
    gate = ffg_w @ shifted2
    ff_out = ff2_w @ (stable_silu(gate) * up)
    x[s] = x[s] + gate_mlp * ff_out

print(f"Output shape: {x.shape}")
print(f"First 8 values: {x[0, :8]}")

# Save for C comparison
def save_bin(name, arr):
    arr.astype(np.float32).tofile(f"{REF_DIR}/{name}.bin")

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
save_bin("w_temb", temb)
save_bin("inp_x", inp_x)
save_bin("inp_rot_cos", rot_cos)
save_bin("inp_rot_sin", rot_sin)
save_bin("inp_adaln_idx", adaln_idx)
save_bin("y_py", x)

print(f"\nAll saved to {REF_DIR}/")
