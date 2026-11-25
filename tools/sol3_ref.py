"""sol3_ref.py - vectorised numpy port of Sol3 routing + forward.

Reference for the C11 port. Mirrors
reference/sol3/src/sol3_attn/backends/sm80/_shared/sol3.py:

  pool      : per key block, KC=mean(K) (bf16-rounded), VS=sum(V), C=log2(n*rms)
  moments   : per head, mean/var over blocks of KC, and of C
  query_pool: per query block, QB=mean(Q)
  route     : th1 = mu + B1*sqrt(var+eps);  th2 = mu + mc + B2*sqrt(var+vc+eps)
              exact if proxy>th1 | |qb-kb|<=1 | sink block
              pure  if proxy+C < th2
              mixed otherwise; select tokens with a > am + B3*sqrt(av+eps)
              (a = pooled-query . raw-key logits)
  forward   : every non-exact block contributes ONE representative token
              (key=KC, value=VS, count=n); exact blocks are token-exact;
              mixed blocks replace the representative weight of the selected
              tokens with their exact weight (exp2 exact - exp2 block).

Logits are in log2 units (scale * log2(e)), as upstream.

Usage:
  python tools/sol3_ref.py                # parity vs Triton + beta1 sweep
  python tools/sol3_ref.py --dump-c       # write the C11 parity fixture
"""
import argparse
import json
import os

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, "build")
T, H, D = 944, 56, 128
BLK = 64
LOG2E = 1.4426950408889634


def load(name, t=T, h=H, d=D):
    a = np.fromfile(os.path.join(BIN, name), dtype=np.float32)
    assert a.size == t * h * d, f"{name}={a.size} != {t*h*d}"
    return a.reshape(t, h, d)


def bf16(x):
    t = torch.from_numpy(np.ascontiguousarray(x)).to(torch.bfloat16)
    return t.to(torch.float32).numpy()


def cos(a, b):
    a = torch.as_tensor(a, dtype=torch.float64).flatten()
    b = torch.as_tensor(b, dtype=torch.float64).flatten()
    return float((a @ b) / (a.norm() * b.norm()))


def blocks(t, h, d, arrs):
    n = (t + BLK - 1) // BLK
    cnt = np.full(n, float(BLK), np.float32)
    cnt[-1] = t - (n - 1) * BLK
    out = []
    for a in arrs:
        p = np.zeros((n * BLK, h, d), np.float32)
        p[:t] = a
        out.append(p.reshape(n, BLK, h, d))
    return n, cnt, out


def prepare(k, v):
    t, h, d = k.shape
    n, cnt, (kb, vb) = blocks(t, h, d, [k, v])
    valid = (np.arange(BLK)[None, :] < cnt[:, None].astype(int)).astype(np.float32)  # [n,BLK]
    kc = bf16((kb * valid[:, :, None, None]).sum(axis=1) / cnt[:, None, None])
    vm = vb.sum(axis=1) / cnt[:, None, None]
    dev = (vb - vm[:, None]) * valid[:, :, None, None]
    rms = np.sqrt((dev * dev).sum(axis=(1, 3)) / (cnt[:, None] * d))
    c = np.log2(cnt[:, None] * np.maximum(rms, 1e-6))
    vs = vb.sum(axis=1)
    mom = (kc.mean(axis=0), kc.var(axis=0), c.mean(axis=0), c.var(axis=0))
    return kc, vs, c, mom


def pool_query(q):
    t, h, d = q.shape
    n, cnt, (qb,) = blocks(t, h, d, [q])
    return qb.sum(axis=1) / cnt[:, None, None]


def route(q, k, prep, beta1=2.0, beta2=0.0, beta3=1.0, sink_tokens=0, sink_start=0):
    """flags [H,n,n]: -1 exact, -2 pure, >=0 number of exactly-computed tokens."""
    t, h, d = k.shape
    n = (t + BLK - 1) // BLK
    kc, vs, c, (mk, vk, mc, vc) = prep
    qb = pool_query(q)
    s = (d ** -0.5) * LOG2E

    mu = np.einsum("qhd,hd->qh", qb, mk) * s
    var = np.einsum("qhd,hd->qh", qb * qb, vk) * s * s
    th1 = mu + beta1 * np.sqrt(np.maximum(var, 0) + 1e-6)
    th2 = mu + mc[None, :] + beta2 * np.sqrt(np.maximum(var + vc[None, :], 0) + 1e-6)

    proxy = np.einsum("qhd,jhd->qjh", qb, kc) * s
    local = (np.abs(np.arange(n)[:, None] - np.arange(n)[None, :]) <= 1)
    sink = np.zeros((n, n), bool)
    if sink_tokens:
        s0, s1 = sink_start // BLK, (sink_start + sink_tokens + BLK - 1) // BLK
        sink[:, s0:s1] = True

    ex = (proxy > th1[:, None, :]) | local[:, :, None] | sink[:, :, None]
    pure = (~ex) & ((proxy + c[None, :, :]) < th2[:, None, :])
    mix = ~ex & ~pure

    flags = np.where(ex, -1, np.where(pure, -2, 0)).astype(np.int32)
    mask = np.zeros((h, n, n, BLK), np.uint8)

    if mix.any():
        _, cnt, (kb,) = blocks(t, h, d, [k])
        a = np.einsum("qhd,jkhd->qjhk", qb, kb) * s
        valid = (np.arange(BLK)[None, :] < cnt[:, None].astype(int)).astype(np.float32)
        am = (a * valid[None, :, None, :]).sum(-1) / cnt[None, :, None]
        av = (((a - am[..., None]) ** 2) * valid[None, :, None, :]).sum(-1) / cnt[None, :, None]
        sel = (a > am[..., None] + beta3 * np.sqrt(np.maximum(av, 0) + 1e-6)[..., None]) \
            & (valid[None, :, None, :] > 0) & mix[:, :, :, None]
        cnt_sel = sel.sum(-1)
        flags = np.where(ex, -1, np.where(pure, -2, cnt_sel)).astype(np.int32).transpose(2, 0, 1)
        idx = np.argsort(~sel, axis=-1, kind="stable")
        for hh in range(h):
            qi, jj = np.nonzero(cnt_sel[:, :, hh] > 0)
            for q_i, j_i in zip(qi, jj):
                csel = int(cnt_sel[q_i, j_i, hh])
                mask[hh, q_i, j_i, :csel] = idx[q_i, j_i, hh, :csel]
    else:
        flags = flags.transpose(2, 0, 1)
    return flags, mask


def forward(q, k, v, prep, flags, mask):
    t, h, d = q.shape
    n = (t + BLK - 1) // BLK
    kc, vs, c, _ = prep
    s = (d ** -0.5) * LOG2E
    _, cnt, (kb, vb) = blocks(t, h, d, [k, v])
    out = np.zeros((t, h, d), np.float32)

    for qi in range(n):
        qs, qe = qi * BLK, min(t, (qi + 1) * BLK)
        qq = q[qs:qe]
        fl = flags[:, qi, :]
        base = np.einsum("qhd,jhd->qhj", qq, kc) * s
        for hh in range(h):
            f = fl[hh]
            nonex = f != -1
            m = base[:, hh, nonex].max(axis=1) if nonex.any() else np.full(qe - qs, -np.inf, np.float32)
            ex_logits, mix_logits = {}, {}
            for j in np.nonzero(f == -1)[0]:
                lg = qq[:, hh] @ kb[j, :, hh].T * s
                ex_logits[j] = lg
                m = np.maximum(m, lg.max(axis=1))
            for j in np.nonzero(f >= 0)[0]:
                csel = int(f[j])
                if csel:
                    tidx = mask[hh, qi, j, :csel].astype(int)
                    lg = qq[:, hh] @ kb[j, :, hh][tidx].T * s
                    mix_logits[j] = (tidx, lg)
                    m = np.maximum(m, lg.max(axis=1))
            m = m[:, None]
            num = np.zeros((qe - qs, d), np.float32)
            den = np.zeros((qe - qs,), np.float32)
            if nonex.any():
                w = np.exp2(base[:, hh, nonex] - m)
                num += w @ vs[nonex, hh]
                den += (w * cnt[nonex]).sum(axis=1)
            for j, lg in ex_logits.items():
                w = np.exp2(lg - m)
                num += w @ vb[j, :, hh]
                den += w.sum(axis=1)
            for j, (tidx, lg) in mix_logits.items():
                w = np.exp2(lg - m) - np.exp2(base[:, hh, j:j + 1] - m)
                num += w @ vb[j, :, hh][tidx]
                den += w.sum(axis=1)
            out[qs:qe, hh] = num / np.maximum(den, 1e-30)[:, None]
    return out


def sol3(q, k, v, beta1=2.0, beta2=0.0, beta3=1.0, sink_tokens=0, sink_start=0, stats=None):
    prep = prepare(k, v)
    flags, mask = route(q, k, prep, beta1, beta2, beta3, sink_tokens, sink_start)
    if stats is not None:
        tot = flags.size
        nmix = int((flags >= 0).sum())
        stats.update(exact=float((flags == -1).sum()) / tot,
                     pure=float((flags == -2).sum()) / tot,
                     mixed=float(nmix) / tot,
                     selected_frac=float(flags.clip(min=0).sum()) / max(1, nmix * BLK))
    return forward(q, k, v, prep, flags, mask), flags


def dense(a, b, c):
    lg = np.einsum("thd,shd->hts", a, b) * (D ** -0.5)
    lg -= lg.max(-1, keepdims=True)
    w = np.exp(lg)
    num = np.einsum("hts,shd->thd", w, c)
    den = w.sum(-1).T[:, :, None]
    return num / den


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump-c", action="store_true")
    ap.add_argument("--tau", type=float, default=1.0)
    args = ap.parse_args()
    beta1 = args.tau + 1.0

    q, k, v = bf16(load("c_q_post_rope.bin")), bf16(load("c_k_post_rope.bin")), bf16(load("c_v.bin"))
    dref = dense(load("c_q_post_rope.bin"), load("c_k_post_rope.bin"), load("c_v.bin"))

    st = {}
    out, flags = sol3(q, k, v, beta1=beta1, sink_tokens=76, sink_start=0, stats=st)

    refp = os.path.join(BIN, "sol3_ref_out.bin")
    if os.path.exists(refp):
        tri = np.fromfile(refp, np.float32).reshape(T, H, D)
        print(f"parity vs upstream Triton: cos {cos(out, tri):.7f} maxabs {np.abs(out-tri).max():.5f}")

    print(f"tau={args.tau} beta1={beta1}: cos vs dense {cos(out, dref):.6f} maxabs {np.abs(out-dref).max():.4f}"
          f" | exact {st['exact']*100:.1f}% pure {st['pure']*100:.1f}% mixed {st['mixed']*100:.1f}%"
          f" sel {st['selected_frac']*100:.1f}%")

    print("\nbeta1 sweep:")
    for b1 in (2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 20.0):
        s2 = {}
        o, _ = sol3(q, k, v, beta1=b1, sink_tokens=76, stats=s2)
        print(f"  beta1={b1:5.1f} cos {cos(o, dref):.6f} maxabs {np.abs(o-dref).max():6.3f}"
              f" exact {s2['exact']*100:5.1f}% pure {s2['pure']*100:5.1f}% mixed {s2['mixed']*100:5.1f}%"
              f" sel {s2['selected_frac']*100:4.1f}%")

    if args.dump_c:
        dd = os.path.join(BIN, "sol3_fixture")
        os.makedirs(dd, exist_ok=True)
        for nm, a in (("q", q), ("k", k), ("v", v)):
            np.ascontiguousarray(a, np.float32).tofile(os.path.join(dd, f"{nm}.bin"))
        cfg = dict(T=T, H=H, D=D, BLK=BLK, beta1=beta1, beta2=0.0, beta3=1.0,
                   sink_tokens=76, sink_start=0, scale=D ** -0.5)
        json.dump(cfg, open(os.path.join(dd, "cfg.json"), "w"), indent=1)
        np.ascontiguousarray(out, np.float32).tofile(os.path.join(dd, "out_ref.bin"))
        np.ascontiguousarray(flags, np.int32).tofile(os.path.join(dd, "flags_ref.bin"))
        np.ascontiguousarray(dref, np.float32).tofile(os.path.join(dd, "dense_ref.bin"))
        print(f"\nfixture -> {dd}")


if __name__ == "__main__":
    main()
