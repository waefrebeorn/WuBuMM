"""sol3_probe.py - run the upstream Sol3 Triton routing kernels on our real H3 Q/K/V.

Loads the block-0 post-RoPE Q/K/V dumps from build/, casts to BF16 like the
upstream operator, and compares Sol3 against dense attention.

Usage: .venv_wubumm/Scripts/python.exe tools/sol3_probe.py [--tau 1.0] [--sink 76]
"""
import argparse
import os
import sys
import time

import torch
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOL3_SRC = os.path.join(ROOT, "reference", "sol3", "src")
sys.path.insert(0, SOL3_SRC)

T, H, D = 944, 56, 128
BIN = os.path.join(ROOT, "build")


def load(name):
    p = os.path.join(BIN, name)
    if not os.path.exists(p):
        raise SystemExit(f"missing dump {p}")
    n = os.path.getsize(p) // 4
    if n != T * H * D:
        raise SystemExit(f"{name}: {n} floats, expected {T*H*D}")
    a = np.fromfile(p, dtype=np.float32)
    return torch.from_numpy(a.copy()).view(1, T, H, D)


def cos(a, b):
    a = a.flatten().double()
    b = b.flatten().double()
    return float(torch.dot(a, b) / (a.norm() * b.norm()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tau", type=float, default=1.0)
    ap.add_argument("--sink", type=int, default=76)
    ap.add_argument("--out", default=os.path.join(BIN, "sol3_ref_out.bin"))
    args = ap.parse_args()

    q32, k32, v32 = load("c_q_post_rope.bin"), load("c_k_post_rope.bin"), load("c_v.bin")
    print(f"loaded T={T} H={H} D={D}  q rms={q32.pow(2).mean().sqrt():.5f} "
          f"k rms={k32.pow(2).mean().sqrt():.5f} v rms={v32.pow(2).mean().sqrt():.5f}")

    dev = "cuda"
    q = q32.to(dev, torch.bfloat16).contiguous()
    k = k32.to(dev, torch.bfloat16).contiguous()
    v = v32.to(dev, torch.bfloat16).contiguous()

    # fp32 dense oracle (the thing Sol3 must approximate)
    t0 = time.time()
    d32 = torch.nn.functional.scaled_dot_product_attention(
        q32.to(dev).transpose(1, 2), k32.to(dev).transpose(1, 2), v32.to(dev).transpose(1, 2)
    ).transpose(1, 2)
    torch.cuda.synchronize()
    t_dense32 = time.time() - t0

    t0 = time.time()
    db = torch.nn.functional.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)
    torch.cuda.synchronize()
    t_densebf = time.time() - t0
    print(f"dense fp32 {t_dense32*1e3:.1f} ms | dense bf16 {t_densebf*1e3:.1f} ms | bf16-vs-fp32 cos {cos(db, d32):.7f}")

    import sol3_attn.backends.sm80._shared.sol3 as S

    def run(tau, sink):
        torch.cuda.synchronize()
        t0 = time.time()
        out = S._sol3(q, k, v, tau=tau, sink_tokens=sink, sink_start=0)
        torch.cuda.synchronize()
        return out, time.time() - t0

    try:
        ref_qb, ref_flags, ref_mask = None, None, None
        out, dt = run(args.tau, args.sink)
    except Exception as e:
        print(f"TRITON-FAIL {type(e).__name__}: {str(e)[:600]}")
        raise SystemExit(2)

    print(f"sol3 tau={args.tau} sink={args.sink}: {dt*1e3:.1f} ms  "
          f"cos vs dense-fp32 {cos(out, d32):.6f}  vs dense-bf16 {cos(out, db):.6f}")
    d = (out.float() - d32).abs()
    print(f"  maxabs {d.max().item():.5f}  meanabs {d.mean().item():.6f}  "
          f"out rms {out.float().pow(2).mean().sqrt():.5f} vs dense {d32.pow(2).mean().sqrt():.5f}")

    # route statistics from the prepared buffers
    n = (T + 63) // 64
    with torch.no_grad():
        kc, vs, c, m = S.prepare(k, v)
        qb = torch.empty((1 * H, n, D), device=q.device, dtype=torch.float32)
        S.query_pool[(n, 1 * H)](q, qb, T, n, H, D, num_warps=4, num_stages=1)
        flags = torch.empty((1 * H, n, n), device=q.device, dtype=torch.int32)
        mask = torch.empty((1 * H, n, n, 64), device=q.device, dtype=torch.uint8)
        S.route[(triton_cdiv(n, 16), n, 1 * H)](qb, k, kc, c, m, flags, mask, D ** -0.5, T, n, H, D,
                                                 args.tau + S.BETA1_DELTA, S.BETA2, S.BETA3,
                                                 0, triton_cdiv(args.sink, 64),
                                                 num_warps=4, num_stages=1)
    flags = flags.long()
    tot = flags.numel()
    ex = (flags == -1).sum().item()
    pu = (flags == -2).sum().item()
    mx = (flags >= 0).sum().item()
    sel = (flags.clamp(min=0)).sum().item()
    print(f"route: blocks={n} pairs/head={n*n} exact={ex/tot*100:.1f}% pure={pu/tot*100:.1f}% mixed={mx/tot*100:.1f}% "
          f"selected_tokens={sel}/{mx*64 if mx else 1} ({sel/max(mx*64,1)*100:.1f}% of mixed tokens)")
    print(f"key-block C stats: mean {c.mean().item():.3f} sd {c.std().item():.3f}")

    out.float().cpu().numpy().tofile(args.out)
    print(f"wrote {args.out}")


def triton_cdiv(a, b):
    return (a + b - 1) // b


if __name__ == "__main__":
    main()
