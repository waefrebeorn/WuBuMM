"""Float64 oracle + audit for BlockAttentionResidual.attend_buffer captures.

Recomputes the aggregation in float64 from the exported fp32 buffers and:
  * reports how far the fp32 reference itself sits from float64 truth
  * optionally exports weights_true.f64 / out_true.f64 so the C11 gate can decide against an oracle at
    least as accurate as the port (the same rule that resolved the SANA softmax gate)

Usage: sana_audit_attnres.py <capture_root> [--dump]
"""
import glob
import json
import os
import sys

import numpy as np


def rel(a, b):
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


root = sys.argv[1] if len(sys.argv) > 1 else r"D:/AI/models/sana_video2/ref_activations/attnres"
dump = "--dump" in sys.argv

for sub in sorted(glob.glob(os.path.join(root, "*"))):
    if not os.path.isdir(sub):
        continue
    meta = json.load(open(os.path.join(sub, "meta.json")))
    n, T, C = meta["source_count"], meta["tokens"], meta["channels"]

    values = np.fromfile(os.path.join(sub, "values.f32"), dtype="<f4").reshape(n, T, C)
    keys = np.fromfile(os.path.join(sub, "keys.f32"), dtype="<f4").reshape(n, T, C)
    query = np.fromfile(os.path.join(sub, "query.f32"), dtype="<f4").reshape(C)
    ref = np.fromfile(os.path.join(sub, "out.f32"), dtype="<f4").reshape(T, C)

    v = values.astype(np.float64)
    k = keys.astype(np.float64)
    q = query.astype(np.float64)

    logits = np.einsum("d,ntd->nt", q, k)                  # (n, T)
    w = np.exp(logits - logits.max(0, keepdims=True))
    w /= w.sum(0, keepdims=True)
    truth = np.einsum("nt,ntd->td", w, v)                   # (T, C)

    print(f"{meta['tag']:<18} n={n} T={T} C={C} partial={meta['has_partial']}")
    print(f"  weights  range [{w.min():.6f}, {w.max():.6f}]  argmax spread {len(np.unique(w.argmax(0)))} sources")
    print(f"  fp32 reference vs float64 truth: rel_L2 {rel(ref, truth):.3e}  max_abs {np.abs(ref - truth).max():.3e}")

    if dump:
        w.T.reshape(-1).astype("<f8").tofile(os.path.join(sub, "weights_true.f64"))
        truth.reshape(-1).astype("<f8").tofile(os.path.join(sub, "out_true.f64"))
        print("  dumped weights_true.f64 / out_true.f64")
