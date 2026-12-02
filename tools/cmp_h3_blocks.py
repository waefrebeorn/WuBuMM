"""Per-block diff: engine hidden states vs the reference oracle's, on identical inputs.

Produces the table that says WHICH block first diverges. A gap that appears at block 0 is structural
(rope, slots, patch proj, attention); a gap that grows smoothly from 1e-5 is quantisation drift.

    python tools/cmp_h3_blocks.py [ref_trace] [engine_dir]

Reference rows are [text|audio|video|pad] padded to 64; the engine packs [text|audio|video] = 47 rows
(the pad is a separate document, so it is dropped). Rows 0..46 line up 1:1.
"""
import sys

import numpy as np

REF = sys.argv[1] if len(sys.argv) > 1 else "build/_ref_trace_partial.f32"
ENG = sys.argv[2] if len(sys.argv) > 2 else "build/_blk/blk"

H = 5376
N_ENG, N_REF = 47, 64
per_ref = N_REF * H
per_eng = N_ENG * H

raw = np.fromfile(REF, dtype=np.float32)
nblk = raw.size // per_ref
print(f"reference trace: {raw.size} floats = {nblk} block(s) x {N_REF} rows x {H}")
ref = raw[: nblk * per_ref].reshape(nblk, N_REF, H)

rows = []
for b in range(nblk):
    g = np.fromfile(f"{ENG}{b}.f32", dtype=np.float32)
    if g.size != per_eng:
        print(f"block {b}: engine dump size {g.size} != {per_eng}, stop")
        break
    e = g.reshape(N_ENG, H)
    w = ref[b, :N_ENG]
    cos = float(e.ravel() @ w.ravel() / (np.linalg.norm(e) * np.linalg.norm(w) + 1e-30))
    rms_e, rms_w = float(np.sqrt((e ** 2).mean())), float(np.sqrt((w ** 2).mean()))
    mx = float(np.abs(e - w).max())
    rows.append((b, cos, mx, rms_e, rms_w))

print(f"{'blk':>3} {'cos':>12} {'max|diff|':>10} {'rms engine':>11} {'rms ref':>11}")
for b, cos, mx, re_, rw in rows:
    print(f"{b:>3} {cos:>12.9f} {mx:>10.4g} {re_:>11.4f} {rw:>11.4f}")

first_bad = next((r for r in rows if r[1] < 0.999), None)
print()
if first_bad:
    b, cos, mx, re_, rw = first_bad
    prev = rows[b - 1] if b else None
    print(f"first block below 0.999: {b} (cos {cos:.9f})"
          + (f", previous {prev[0]} at {prev[1]:.9f}" if prev else ""))
else:
    print("every traced block is >= 0.999")
