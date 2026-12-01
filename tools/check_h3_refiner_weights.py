"""Are the exported conditioning weights actually the checkpoint's weights?

Dequantises <label>.i8 * <label>.scale (one scale per output row) and compares to the fp16 tensor.
Catches a scale written as max|row| instead of max|row|/127, a transposed write, or a wrong row
slice -- all of which leave the shape right and the numbers wrong.
"""
import json, struct, sys
import numpy as np

CKPT = "D:/models/h3/minimax_h3_pi4step_f16.safetensors"
WD = "D:/models/h3_q8_weights"

PAIRS = [
    ("condition_proj", "condition_proj.weight", (5376, 5120), 0, 5376),
    ("refiner_b0_q", "token_refiner.blocks.0.attn.qkv_proj.weight", (21504, 5376), 0, 7168),
    ("refiner_b0_k", "token_refiner.blocks.0.attn.qkv_proj.weight", (21504, 5376), 7168, 7168),
    ("refiner_b0_v", "token_refiner.blocks.0.attn.qkv_proj.weight", (21504, 5376), 14336, 7168),
    ("refiner_b0_out", "token_refiner.blocks.0.attn.out_proj.weight", (5376, 7168), 0, 5376),
    ("refiner_b0_ff1", "token_refiner.blocks.0.mlp.fc1.weight", (28672, 5376), 0, 14336),
    ("refiner_b0_ffg", "token_refiner.blocks.0.mlp.fc1.weight", (28672, 5376), 14336, 14336),
    ("refiner_b0_ff2", "token_refiner.blocks.0.mlp.fc2.weight", (5376, 14336), 0, 5376),
]

f = open(CKPT, "rb")
n = struct.unpack("<Q", f.read(8))[0]
hdr = json.loads(f.read(n))
base = 8 + n
cache = {}


def tensor(name):
    if name in cache:
        return cache[name]
    e = hdr[name]
    s, t = e["data_offsets"]
    f.seek(base + s)
    raw = f.read(t - s)
    if e["dtype"] == "F16":
        a = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
    elif e["dtype"] == "F32":
        a = np.frombuffer(raw, dtype=np.float32)
    else:
        a = (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
    cache[name] = a.reshape(e["shape"])
    return cache[name]


def load(label, n_i8, n_sc):
    w = np.fromfile(f"{WD}/{label}.i8", dtype=np.int8)
    sc = np.fromfile(f"{WD}/{label}.scale", dtype=np.float32)
    return w, sc


ok = 0
for label, name, shape, r0, nr in PAIRS:
    M, K = shape
    w, sc = load(label, nr * K, nr)
    if w.size != nr * K or sc.size != nr:
        print(f"FAIL {label}: size {w.size} (want {nr*K}), scales {sc.size} (want {nr})")
        continue
    ref = tensor(name)[r0:r0 + nr]
    est = (w.reshape(nr, K).astype(np.float32) * sc[:, None])
    diff = est - ref
    rel = float(np.linalg.norm(diff) / (np.linalg.norm(ref) + 1e-30))
    cos = float((est.ravel() @ ref.ravel()) / (np.linalg.norm(est) * np.linalg.norm(ref) + 1e-30))
    good = rel < 0.02
    ok += good
    print(f"{'OK  ' if good else 'FAIL'} {label:18s} rms-rel {rel:.3e} cos {cos:.9f} "
          f"ref|max| {np.abs(ref).max():.4f} sc|max| {sc.max():.5f}")
print(f"\n{ok}/{len(PAIRS)} exported conditioning matrices match the checkpoint")
