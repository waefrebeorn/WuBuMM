"""Textenc oracle v2: manual Qwen3-VL-32B layer50 forward in plain torch.

Dequantizes the SAME quanto-int8 checkpoint the C encoder uses (per-output-channel
scales), streams layer-by-layer from the safetensors mmap (low RAM), runs the
truncated 50-layer text model WITHOUT final norm on CPU bf16, writes the f32 tap.

Semantics mirror Wan2GP's vendored Qwen3VLTextModel for the text-only path:
pre-norm blocks, per-head QK RMSNorm (eps 1e-6), half-split rope (theta 5e6,
positions arange -- MRoPE axes identical for text-only), causal GQA attention,
SwiGLU MLP. Workload is 14 tokens so CPU bf16 is minutes.

Usage: python oracle_text_tap2.py "<prompt>" <out.rawbin> [ids_json_out]
Run: Wan2GP venv python (torch + safetensors + transformers for tokenizer only).
"""
import json
import math
import os as _os
import struct
import sys

import torch
import torch.nn.functional as F
from safetensors import safe_open
# NOTE: do NOT import transformers here -- in this venv its import makes safetensors
# get_tensor segfault on the 1.5GB embed tensor (exit 139, reproduced minimally).
# Token ids come from ORACLE_IDS (comma list) or the known-verified prompt table below.

CKPT = r"D:/code/Wan2GP/ckpts/Qwen3-VL-32B-Instruct/Qwen3-VL-32B-Instruct-layer50_quanto_bf16_int8.safetensors"
CKPT_DIR = r"D:/code/Wan2GP/ckpts/Qwen3-VL-32B-Instruct"
H, LAYERS, HEADS, KVH, HD, INTER = 5120, 50, 64, 8, 128, 25600
THETA, EPS = 5_000_000.0, 1e-6
DTYPE = torch.bfloat16


def rms(x, w):
    return F.rms_norm(x, w.shape, w, EPS)


class STReader:
    """Minimal safetensors reader over plain file I/O (mmap reads intermittently
    segfault in this environment; seek+read of <=131MB tensors is stable)."""

    DT = {"BF16": torch.bfloat16, "I8": torch.int8, "F32": torch.float32, "F16": torch.float16}

    def __init__(self, path):
        self.fh = open(path, "rb")
        n = struct.unpack("<Q", self.fh.read(8))[0]
        self.hdr = json.loads(self.fh.read(n))
        self.base = 8 + n

    def get(self, name):
        info = self.hdr[name]
        lo, hi = info["data_offsets"]
        self.fh.seek(self.base + lo)
        raw = self.fh.read(hi - lo)
        t = torch.frombuffer(bytearray(raw), dtype=self.DT[info["dtype"]])
        return t.view(info["shape"]).clone()


def dequant(f, name):
    """name without language_model. prefix, e.g. layers.0.self_attn.q_proj.weight"""
    w = f.get(f"language_model.{name}._data").to(torch.float32) * f.get(f"language_model.{name}._scale").to(torch.float32)
    return w.to(DTYPE)


def plain(f, name):
    return f.get(f"language_model.{name}").to(DTYPE)


def embed_rows(ids):
    """Read only the needed embed rows by raw seek (get_tensor on the 1.5GB embed
    intermittently segfaults in this environment; 14 rows is 143KB)."""
    with open(CKPT, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        hdr = json.loads(fh.read(n))
        info = hdr["language_model.embed_tokens.weight"]
        base = 8 + n + info["data_offsets"][0]
        rows = []
        for tid in ids:
            fh.seek(base + tid * H * 2)
            raw = fh.read(H * 2)
            rows.append(torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).clone())
    return torch.stack(rows)


def main():
    prompt, out_path = sys.argv[1], sys.argv[2]
    torch.set_num_threads(16)

    import os
    if os.environ.get("ORACLE_IDS"):
        ids = [int(v) for v in os.environ["ORACLE_IDS"].split(",")]
    elif len(sys.argv) > 3 and sys.argv[3]:
        ids = [int(v) for v in sys.argv[3].split(",")]
    else:
        raise SystemExit("provide token ids via ORACLE_IDS env or argv[3] (comma list)")
    print(f"token ids ({len(ids)}): {ids}", flush=True)
    seq = len(ids)
    inv_freq = 1.0 / (THETA ** (torch.arange(0, HD, 2, dtype=torch.float32) / HD))  # [64]
    pos = torch.arange(seq, dtype=torch.float32)
    ang = torch.outer(pos, inv_freq)                       # [seq, 64]
    cos = torch.cat([ang.cos(), ang.cos()], dim=-1).to(DTYPE)   # [seq,128] duplicated halves
    sin = torch.cat([ang.sin(), ang.sin()], dim=-1).to(DTYPE)

    f = STReader(CKPT)
    if True:
        emb = embed_rows(ids)                              # [seq, H] bf16 (rows only)
        print(f"embed rows {tuple(emb.shape)} {emb.dtype}", flush=True)
        x = emb
        print(f"x0 {tuple(x.shape)} rms={x.float().pow(2).mean().sqrt().item():.4f}", flush=True)
        for li in range(LAYERS):
            if li == 0:
                print("layer0 start", flush=True)
            p = f"layers.{li}"
            h = rms(x, plain(f, f"{p}.input_layernorm.weight"))
            if li == 0:
                print(f" L0 xn rms={h.float().pow(2).mean().sqrt().item():.4f}", flush=True)
                h.float().numpy().tofile("C:/HOT/cache/oracle_xn1_l0.bin")
            wq = dequant(f, f"{p}.self_attn.q_proj.weight")
            wk = dequant(f, f"{p}.self_attn.k_proj.weight")
            wv = dequant(f, f"{p}.self_attn.v_proj.weight")
            if li == 0: print(" dequant qkv done", flush=True)
            q = (h @ wq.t()).view(seq, HEADS, HD)
            k = (h @ wk.t()).view(seq, KVH, HD)
            v = (h @ wv.t()).view(seq, KVH, HD)
            del wq, wk, wv
            q = rms(q, plain(f, f"{p}.self_attn.q_norm.weight"))
            k = rms(k, plain(f, f"{p}.self_attn.k_norm.weight"))
            # half-split rope: pair (d, d+64)
            def rope(t):
                t = t.float()
                a, b = t[..., : HD // 2], t[..., HD // 2:]
                c = cos.float()[:, : HD // 2].unsqueeze(1)   # [seq,1,64] over heads
                s = sin.float()[:, : HD // 2].unsqueeze(1)
                a2 = a * c - b * s
                b2 = b * c + a * s
                return torch.cat([a2, b2], dim=-1).to(DTYPE)
            q, k = rope(q), rope(k)
            if li == 0: print(f" L0 q rms={q.float().pow(2).mean().sqrt().item():.4f} k rms={k.float().pow(2).mean().sqrt().item():.4f} v rms={v.float().pow(2).mean().sqrt().item():.4f}", flush=True)
            # GQA causal attention
            qh = q.transpose(0, 1)                                        # [64, seq, hd]
            kh = k.repeat_interleave(HEADS // KVH, dim=1).transpose(0, 1) # [64, seq, hd] (kv head = q//8)
            vh = v.repeat_interleave(HEADS // KVH, dim=1).transpose(0, 1)
            mask = torch.triu(torch.full((seq, seq), float("-inf"), dtype=DTYPE), diagonal=1)
            att = torch.softmax(qh.float() @ kh.float().transpose(1, 2) / math.sqrt(HD) + mask.float(), dim=-1)
            if li == 0: print(" attn scores done", flush=True)
            o = (att.to(DTYPE) @ vh).transpose(0, 1).reshape(seq, HEADS * HD)
            if li == 0:
                print(f" L0 attn_concat rms={o.float().pow(2).mean().sqrt().item():.4f}", flush=True)
                o.float().numpy().tofile("C:/HOT/cache/oracle_attnout_l0.bin")
                q.float().numpy().tofile("C:/HOT/cache/oracle_q_l0.bin")
                k.float().numpy().tofile("C:/HOT/cache/oracle_k_l0.bin")
                v.float().numpy().tofile("C:/HOT/cache/oracle_v_l0.bin")
            wo = dequant(f, f"{p}.self_attn.o_proj.weight")
            x = x + o @ wo.t()
            del wo, o, qh, kh, vh, att, q, k, v
            h = rms(x, plain(f, f"{p}.post_attention_layernorm.weight"))
            wg = dequant(f, f"{p}.mlp.gate_proj.weight")
            wu = dequant(f, f"{p}.mlp.up_proj.weight")
            gate = h @ wg.t()
            up = h @ wu.t()
            del wg, wu, h
            ff = F.silu(gate.float()).to(DTYPE) * up
            if li == 0:
                print(f" L0 gate rms={gate.float().pow(2).mean().sqrt().item():.4f} ff rms={ff.float().pow(2).mean().sqrt().item():.4f}", flush=True)
                ff.float().numpy().tofile("C:/HOT/cache/oracle_ff_l0.bin")
            del gate, up
            wd = dequant(f, f"{p}.mlp.down_proj.weight")
            _down = ff @ wd.t()
            x = x + _down
            if li == 0:
                print(f" L0 mlp_down_out rms={_down.float().pow(2).mean().sqrt().item():.4f}", flush=True)
                _down.float().numpy().tofile("C:/HOT/cache/oracle_downout_l0.bin")
            del wd, ff, _down
            if li % 10 == 0 or li == LAYERS - 1:
                print(f"layer {li} done rms={x.float().pow(2).mean().sqrt().item():.4f}", flush=True)
            if _os.environ.get("ORACLE_DUMP_LAYERS"):
                x.float().numpy().tofile(f"C:/HOT/cache/oracle_layer{li:02d}.bin")
    tap = x.float()
    print(f"tap shape {tuple(tap.shape)} rms={tap.pow(2).mean().sqrt().item():.4f}", flush=True)
    tap.numpy().tofile(out_path)
    print(f"wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
