"""sol3_frontier.py - fidelity/sparsity frontier for Sol3 on our real H3 block.

Sweeps the exact-block threshold (beta1) and the difficulty offset (beta2) and
reports cosine against dense fp32 attention plus the share of token work kept.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sol3_ref as R

q = R.bf16(R.load("c_q_post_rope.bin"))
k = R.bf16(R.load("c_k_post_rope.bin"))
v = R.bf16(R.load("c_v.bin"))
dref = R.dense(R.load("c_q_post_rope.bin"), R.load("c_k_post_rope.bin"), R.load("c_v.bin"))

# token work kept = exact blocks (64 tokens each) + mixed selected tokens
#                   + mixed unselected (1 rep token each) + pure (1 rep token)
cfgs = []
for b1 in (0.0, 0.5, 1.0, 1.5, 2.0):
    for b2 in (0.0, -1.0, -2.0):
        cfgs.append((b1, b2, 1.0))
cfgs += [(1.0, 0.0, 0.0), (1.0, 0.0, 0.5), (1.0, 0.0, 2.0), (2.0, 0.0, 0.5), (2.0, 0.0, 0.0)]

print(f"{'b1':>4} {'b2':>5} {'b3':>4} {'cos':>9} {'work':>6} {'exact%':>7} {'pure%':>6} {'mixed%':>7} {'sel%':>6}")
best = None
for b1, b2, b3 in cfgs:
    st = {}
    out, flags = R.sol3(q, k, v, beta1=b1, beta2=b2, beta3=b3, sink_tokens=76, stats=st)
    c = R.cos(out, dref)
    n = (R.T + 63) // 64
    pairs = flags.size
    exact = int((flags == -1).sum())
    pure = int((flags == -2).sum())
    mixed = int((flags >= 0).sum())
    sel = int(flags.clip(min=0).sum())
    # representative cost: 1 token per non-exact block, 64 per exact block
    work = (exact * 64 + mixed * 1 + pure * 1 + sel) / float(pairs * 64)
    print(f"{b1:4.1f} {b2:5.1f} {b3:4.1f} {c:9.6f} {work*100:5.1f}% {st['exact']*100:6.1f}% "
          f"{st['pure']*100:5.1f}% {st['mixed']*100:6.1f}% {st['selected_frac']*100:5.1f}%")
    if c >= 0.99 and (best is None or work < best[0]):
        best = (work, c, b1, b2, b3)
print()
if best:
    print(f"best config with cos>=0.99: work {best[0]*100:.1f}% cos {best[1]:.6f} "
          f"(b1={best[2]}, b2={best[3]}, b3={best[4]})")
else:
    print("no config reached cos>=0.99")
