"""sol3_diff.py - isolate where the numpy port diverges from the Triton kernel."""
import os, sys
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "reference", "sol3", "src"))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import sol3_ref as R
import sol3_attn.backends.sm80._shared.sol3 as S

qn = R.bf16(R.load("c_q_post_rope.bin"))
kn = R.bf16(R.load("c_k_post_rope.bin"))
vn = R.bf16(R.load("c_v.bin"))
T, H, D = qn.shape
n = (T + 63) // 64

tq = torch.from_numpy(qn).cuda().bfloat16().unsqueeze(0)
tk = torch.from_numpy(kn).cuda().bfloat16().unsqueeze(0)
tv = torch.from_numpy(vn).cuda().bfloat16().unsqueeze(0)

kc_t, vs_t, c_t, m_t = S.prepare(tk, tv)   # torch [1,n,H,D] / [1,n,H] / [1,H,2D+2]

kcn, vsn, cn, mom = R.prepare(kn, vn)
mk, vk, mc, vc = mom
mn = np.concatenate([mk[0], vk[0], [mc[0], vc[0]]])


def cmp(name, a, b):
    a = np.asarray(a, np.float64).ravel(); b = np.asarray(b, np.float64).ravel()
    d = np.abs(a - b)
    print(f"{name:9s} maxabs {d.max():.3e} rel {(d/(np.abs(b)+1e-12)).max():.3e} "
          f"cos {float(a@b/(np.linalg.norm(a)*np.linalg.norm(b)+1e-30)):.8f}")


cmp("KC", kcn, kc_t[0].float().cpu().numpy())
cmp("VS", vsn, vs_t[0].float().cpu().numpy())
cmp("C", cn, c_t[0].float().cpu().numpy())
cmp("moments", mn, m_t[0].float().cpu().numpy())

beta1 = 2.0
prep_r = (kcn, vsn, cn, mom)
fr, mkr = R.route(qn, kn, prep_r, beta1=beta1, sink_tokens=76, sink_start=0)

qb = torch.empty((H, n, D), device="cuda", dtype=torch.float32)
S.query_pool[(n, H)](tq, qb, T, n, H, D, num_warps=4, num_stages=1)
flags = torch.empty((H, n, n), device="cuda", dtype=torch.int32)
mask = torch.empty((H, n, n, 64), device="cuda", dtype=torch.uint8)
S.route[((n + 15) // 16, n, H)](qb, tk, kc_t, c_t, m_t, flags, mask,
                                float(D ** -0.5), T, n, H, D, float(beta1),
                                float(S.BETA2), float(S.BETA3), 0, 2,
                                num_warps=4, num_stages=1)
ft = flags.cpu().numpy()

print(f"flags identical {(fr == ft).mean()*100:.2f}%  numpy exact {(fr==-1).mean()*100:.1f}% "
      f"triton exact {(ft==-1).mean()*100:.1f}%  pure {(fr==-2).mean()*100:.1f}/{(ft==-2).mean()*100:.1f}")
bad = np.argwhere(fr != ft)
print(f"mismatched pairs {len(bad)} of {fr.size}")
if len(bad):
    hh, qi, jj = bad[0]
    print(f"first mismatch h={hh} qi={qi} j={jj}: numpy {fr[hh,qi,jj]} triton {ft[hh,qi,jj]}")

qb_n = R.pool_query(qn)
qbt = qb.cpu().numpy().transpose(1, 0, 2)
print("pooled query maxabs diff", np.abs(qb_n - qbt).max())

# --- numerics for the mismatching pairs -------------------------------------
s64 = D ** -0.5 * R.LOG2E
mkn, vkn, mcn, vcn = mom
rows = []
for hh, qi, jj in bad[:200]:
    qbv = qb_n[qi, hh]
    mu = float(np.dot(qbv, mk[hh]) * s64)
    var = float(np.dot(qbv * qbv, vk[hh]) * s64 * s64)
    sd = np.sqrt(max(var, 0) + 1e-6)
    proxy = float(np.dot(qbv, kcn[jj, hh]) * s64)
    rows.append((proxy - mu, sd, beta1 * sd, proxy + cn[jj, hh] - (mu + mc[hh])))
rows = np.array(rows)
print("mismatch margin over th1: min %.3e max %.3e  median %.3e" %
      (rows[:, 0].min() - (rows[:, 2]).max(), rows[:, 0].max(), np.median(rows[:, 0])))
print("  mean (proxy-mu) %.4f  mean b1*sd %.4f  mean to th2 %.4f" %
      (rows[:, 0].mean(), rows[:, 2].mean(), rows[:, 3].mean()))

# same quantities computed in torch float32 on the GPU (Triton op order)
qb32 = qb[0].float()                     # [H,n,D]
sfl = float(D ** -0.5) * S.LOG2E
mu_t = (qb32 * m_t[0, :, None, :D]).sum(-1) * sfl
var_t = (qb32 * qb32 * m_t[0, :, None, D:2 * D]).sum(-1) * sfl * sfl
th1_t = mu_t + beta1 * (var_t + 1e-6).sqrt()
mu_n = np.einsum("qhd,hd->qh", qb_n, mk) * s64
th1_n = mu_n + beta1 * np.sqrt(np.maximum(np.einsum("qhd,hd->qh", qb_n * qb_n, vk) * s64 * s64, 0) + 1e-6)
d = np.abs(mu_t.cpu().numpy().transpose(1, 0) - mu_n)
print(f"mu torch-vs-numpy maxabs {d.max():.3e}")
d2 = np.abs(th1_t.cpu().numpy().transpose(1, 0) - th1_n)
print(f"th1 torch-vs-numpy maxabs {d2.max():.3e}")
