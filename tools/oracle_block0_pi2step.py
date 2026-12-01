"""oracle_block0_pi2step.py -- reference block-0 for OUR checkpoint, fed the ENGINE'S OWN inputs.

Everything that is not block arithmetic comes from engine dumps, so a mismatch can only be the block:
  x       build/c_block_input_full.bin   [tokens, H]     the exact residual entering block 0
  params  build/c_block_params.bin       [3*6*H]         the exact AdaLN rows the engine computed (tag 0 = video)
  rope    build/c_cos_sin.bin            [tokens, 96]    the exact cos/sin table the engine uploaded
  weights C:/AI_NVMe/models/h3/minimax_h3_pi2step_f16.safetensors  blocks.0.*

Reference semantics are ComfyUI comfy/ldm/minimax/model.py (DiTBlock + Attention + MLP):
  h  = norm1(x) * (1 + scale_msa) + shift_msa
  x  = x + gate_msa * attn(h)
  h2 = norm2(x) * (1 + scale_mlp) + shift_mlp
  x  = x + gate_mlp * mlp(h2)
attention: per-head RMSNorm(q,k) then split-half rope over 96 of head_dim 128, softmax(qk^T/sqrt(128)) @ v.
mlp: fc1 [2*ffn] -> swiglu(silu(gate)*up) -> fc2.

Reports cosine, rms and maxdiff per stage against the engine's c_block0_output.bin / c_attn_buf.bin.
"""
import json
import os
import struct
import sys

import numpy as np

CKPT = "C:/AI_NVMe/models/h3/minimax_h3_pi2step_f16.safetensors"
BUILD = "build"
H = 5376
INNER = 7168
HEADS = 56
HD = 128
FFN = 14336
EPS = 1e-5


def load_header(path):
    f = open(path, "rb")
    n = struct.unpack("<Q", f.read(8))[0]
    hdr = json.loads(f.read(n))
    return f, n, hdr


def read_tensor(f, hdr, name, want=None):
    ent = hdr[name]
    start = 8 + BASE_HDR_LEN + ent["data_offsets"][0]
    end = 8 + BASE_HDR_LEN + ent["data_offsets"][1]
    f.seek(start)
    buf = f.read(end - start)
    dt = ent["dtype"]
    if dt == "F16":
        a = np.frombuffer(buf, dtype=np.float16)
    elif dt == "BF16":
        a = (np.frombuffer(buf, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
    elif dt == "F32":
        a = np.frombuffer(buf, dtype=np.float32)
    else:
        return None
    return a.reshape(ent["shape"])


def weight(f, hdr, prefix):
    """convrot/comfy_quant checkpoint: per-row weight_scale applied to the stored f16 weights."""
    w = read_tensor(f, hdr, prefix + ".weight").astype(np.float32)
    sc = None
    for cand in (prefix + ".weight_scale", prefix + ".weight.weight_scale"):
        if cand in hdr:
            sc = read_tensor(f, hdr, cand).astype(np.float32).reshape(-1)
            break
    if sc is not None and sc.size == w.shape[0]:
        w = w * sc[:, None]
    return w


def rms(x, w):
    return (x / np.sqrt((x * x).mean(axis=-1, keepdims=True) + EPS)) * w


def rope_split_half(q, cos_sin):
    """split-half rotation over the first 96 of 128 dims, pairs (i, i+48)."""
    c = cos_sin[:, :48][:, None, :]
    s = cos_sin[:, 48:][:, None, :]
    out = q.copy()
    a = q[..., :48].copy()
    b = q[..., 48:96].copy()
    out[..., :48] = a * c - b * s
    out[..., 48:96] = b * c + a * s
    return out


def stats(name, got, ref):
    g = got.reshape(-1).astype(np.float64)
    r = ref.reshape(-1).astype(np.float64)
    cos = float(g @ r / (np.linalg.norm(g) * np.linalg.norm(r) + 1e-30))
    gr, rr = float(np.sqrt((g * g).mean())), float(np.sqrt((r * r).mean()))
    md = float(np.max(np.abs(g - r)))
    print(f"  {name:<22} engine rms {rr:>10.4f}  ref rms {gr:>10.4f}  ratio {gr/rr:>7.3f}  cos {cos:>9.6f}  maxdiff {md:>10.3f}")
    return cos, gr / rr


def main():
    global BASE_HDR_LEN
    f, BASE_HDR_LEN, hdr = load_header(CKPT)

    x = np.fromfile(os.path.join(BUILD, "c_block_input_full.bin"), dtype=np.float32)
    params = np.fromfile(os.path.join(BUILD, "c_block_params.bin"), dtype=np.float32)
    cs = np.fromfile(os.path.join(BUILD, "c_cos_sin.bin"), dtype=np.float32)
    eng_out = np.fromfile(os.path.join(BUILD, "c_block0_output.bin"), dtype=np.float32)
    eng_attn = np.fromfile(os.path.join(BUILD, "c_attn_buf.bin"), dtype=np.float32) if os.path.exists(
        os.path.join(BUILD, "c_attn_buf.bin")) else None

    tokens = x.size // H
    x = x.reshape(tokens, H)
    cs = cs.reshape(-1, 96)[:tokens]
    print(f"tokens={tokens} params={params.size} rope rows={cs.shape[0]} engine_out={eng_out.size // H}")

    # AdaLN rows for tag 0 (video): 6 chunks of H, laid out shift, scale, gate, shift, scale, gate
    P = params[: 6 * H].reshape(6, H)
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = P

    W = lambda n: weight(f, hdr, "blocks.0." + n)
    norm1 = read_tensor(f, hdr, "blocks.0.norm1.weight").astype(np.float32)
    norm2 = read_tensor(f, hdr, "blocks.0.norm2.weight").astype(np.float32)
    qn = read_tensor(f, hdr, "blocks.0.attn.q_norm.weight").astype(np.float32)
    kn = read_tensor(f, hdr, "blocks.0.attn.k_norm.weight").astype(np.float32)

    # Prefer the ENGINE'S OWN dequantized weights (H3_DUMP_WEIGHTS=1). The checkpoint marks these tensors
    # comfy_quant:convrot, and guessing a per-row weight_scale dequantizes them ~45x too small, which
    # manufactures a fake near-identity reference. Using the engine's buffers removes quantization from
    # the comparison: same weights both sides, only the arithmetic can differ.
    def eng_w(name, shape):
        p = os.path.join(BUILD, name)
        if not os.path.exists(p):
            return None
        a = np.fromfile(p, dtype=np.float16).astype(np.float32)
        if a.size != int(np.prod(shape)):
            print(f"  !! {name}: {a.size} halves, expected {int(np.prod(shape))}")
            return None
        return a.reshape(shape)

    w_qkv = eng_w("w_qkv.f16", (3 * INNER, H))
    w_out = eng_w("w_out.f16", (H, INNER))
    w_fc1 = eng_w("w_fc1.f16", (2 * FFN, H))
    w_fc2 = eng_w("w_fc2.f16", (H, FFN))
    if w_qkv is None:
        w_qkv = W("attn.qkv_proj")
        print("  (qkv from checkpoint, NOT engine-dequantized)")
    if w_out is None:
        w_out = W("attn.out_proj")
    if w_fc1 is None:
        w_fc1 = W("mlp.fc1")
    if w_fc2 is None:
        w_fc2 = W("mlp.fc2")
    print(f"  weights: qkv {w_qkv.shape} rms {float(np.sqrt((w_qkv*w_qkv).mean())):.5f}"
          f" | out rms {float(np.sqrt((w_out*w_out).mean())):.5f}"
          f" | fc1 rms {float(np.sqrt((w_fc1*w_fc1).mean())):.5f}")

    rms0 = float(np.sqrt((x * x).mean()))
    print(f"input rms {rms0:.4f}")

    # ---- attention branch ----
    h1 = rms(x, norm1) * (1.0 + scale_msa) + shift_msa
    qkv = h1 @ w_qkv.T
    q, k, v = qkv[:, :INNER], qkv[:, INNER:2 * INNER], qkv[:, 2 * INNER:]
    q = q.reshape(tokens, HEADS, HD); k = k.reshape(tokens, HEADS, HD); v = v.reshape(tokens, HEADS, HD)
    q = rope_split_half(rms(q, qn), cs)
    k = rope_split_half(rms(k, kn), cs)
    attn = np.zeros((tokens, HEADS, HD), dtype=np.float32)
    scale = 1.0 / np.sqrt(HD)
    for hh in range(HEADS):
        sc = (q[:, hh, :] @ k[:, hh, :].T) * scale
        sc -= sc.max(axis=-1, keepdims=True)
        p = np.exp(sc); p /= p.sum(axis=-1, keepdims=True)
        attn[:, hh, :] = p @ v[:, hh, :]
    attn = attn.reshape(tokens, INNER)
    o = attn @ w_out.T
    x1 = x + gate_msa * o

    p1 = os.path.join(BUILD, "s_x1.bin")
    if os.path.exists(p1):
        r1 = np.fromfile(p1, dtype=np.float32)
        if r1.size == tokens * H:
            stats("x1 (attn residual)", x1, r1.reshape(tokens, H))
        else:
            print(f"  (s_x1.bin {r1.size} floats, expected {tokens*H})")

    if eng_attn is not None and eng_attn.size == tokens * INNER:
        stats("attn (o_proj)", o, eng_attn.reshape(tokens, INNER))

    # ---- mlp branch ----
    h2 = rms(x1, norm2) * (1.0 + scale_mlp) + shift_mlp
    ff = h2 @ w_fc1.T
    g, up = ff[:, :FFN], ff[:, FFN:]
    sw = (g / (1.0 + np.exp(-g))) * up
    mlp = sw @ w_fc2.T
    x2 = x1 + gate_mlp * mlp

    if eng_out.size == tokens * H:
        stats("block0 output", x2, eng_out.reshape(tokens, H))
        stats("mlp out (x2-x1)", mlp, eng_out.reshape(tokens, H) - x1)
    print(f"ref block0 out rms {float(np.sqrt((x2*x2).mean())):.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
