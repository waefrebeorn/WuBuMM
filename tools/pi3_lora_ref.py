#!/usr/bin/env python3
"""Emit reference LoRA deltas from a shipped pi-H3 adapter for src/h3vk2_pi3_parity.c.

usage: pi3_lora_ref.py <adapter.safetensors> <case_dir>

Every case is discovered from the file, not listed by hand: we take the first block that carries a LoRA pair for
each adapter suffix, so an adapter with different block counts still produces cases. The canonical name written to
meta.txt is the *inverse* of the alias table in src/h3vk2_pi3.c; the C gate resolves that canonical name through
pi3_key() and asserts the resolved key equals the key this script used -- which is what catches mapping drift in
either direction.
"""
import json, os, struct, sys
import numpy as np

suffix_map = {  # adapter suffix -> canonical name fragment
    "attn.to_out.0": "attn.out_proj",
    "ff.net.0.proj": "mlp.fc1",
    "ff.net.2": "mlp.fc2",
    "adaln_proj.linear": "adaln_proj.linear",
}

def load(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        hdr.pop("__metadata__", None)
        base = 8 + n
        f.seek(0); blob = f.read()
    return hdr, blob, base

def np_dtype(dt):
    return {"F16": np.float16, "BF16": None, "F32": np.float32, "I8": np.int8, "U8": np.uint8}[dt]

def tensor(hdr, blob, base, name):
    e = hdr[name]; s, t = e["data_offsets"]
    dt = np_dtype(e["dtype"])
    assert dt is not None, f"{name}: {e['dtype']} not handled here"
    return np.frombuffer(blob, dtype=dt, count=(t - s) // np.dtype(dt).itemsize, offset=base + s).reshape(e["shape"])

def main():
    adapter, outdir = sys.argv[1], sys.argv[2]
    os.makedirs(outdir, exist_ok=True)
    hdr, blob, base = load(adapter)
    cases, seen = [], set()
    for name in sorted(hdr):
        if not name.endswith(".lora_A.weight"):
            continue
        block = name.split(".")[1]
        stem = name[:-len(".lora_A.weight")]           # transformer_blocks.N.<suffix>
        suffix = stem.split(".", 2)[2]
        if suffix not in suffix_map or suffix in seen:
            continue
        seen.add(suffix)
        bkey = f"transformer_blocks.{block}.{suffix}.lora_B.weight"
        A = tensor(hdr, blob, base, name).astype(np.float64)
        B = tensor(hdr, blob, base, bkey).astype(np.float64)
        rank, in_dim = A.shape
        out_dim = B.shape[0]
        assert B.shape[1] == rank
        delta = (B @ A).astype(np.float32)             # float64 accumulation -> f32, same as the C kernel
        # Full matrices are hundreds of MB per case, so the gate compares 64 spread rows exactly and the whole
        # matrix through two float64 aggregates that cannot be hit by luck.
        rows = sorted({(out_dim - 1) * i // 63 for i in range(64)})
        fname = f"{block}_{suffix.replace('.', '_')}.rows.f32"
        np.ascontiguousarray(delta[rows]).astype("<f4").tofile(os.path.join(outdir, fname))
        idxname = f"{block}_{suffix.replace('.', '_')}.rows.i32"
        np.array(rows, dtype="<i4").tofile(os.path.join(outdir, idxname))
        d64 = delta.astype(np.float64)
        print(f"  rows={len(rows)} sum={d64.sum():.6e} sumsq={(d64*d64).sum():.6e} max_abs={np.abs(d64).max():.6e}")
        cases.append((f"blocks.{block}.{suffix_map[suffix]}", name, block, out_dim, in_dim, rank, fname, idxname,
                      float(d64.sum()), float((d64*d64).sum()), float(np.abs(d64).max())))
        print(f"case {cases[-1][0]}: A{A.shape} B{B.shape} -> delta {delta.shape}")

    # a block that ships full weights instead of LoRA must report "nothing to apply"
    lo, hi = 0, 0
    for name in hdr:
        if name.startswith("transformer_blocks."):
            b = int(name.split(".")[1]); lo, hi = min(lo, b), max(hi, b)
    dense = next((b for b in range(hi, lo - 1, -1) if not any(n.startswith(f"transformer_blocks.{b}.") and n.endswith("lora_A.weight") for n in hdr)), None)
    with open(os.path.join(outdir, "meta.txt"), "w") as f:
        f.write(f"tensors {len(hdr)}\n")
        s = sum(1 for n in hdr if n.endswith('.lora_A.weight'))
        f.write(f"lora_pairs {s}\n")
        f.write(f"dense_block {dense if dense is not None else -1}\n")
        for c in cases:
            f.write("case {} {} {} {} {} {} {} {:.9e} {:.9e} {:.9e}\n".format(
                c[0], c[1], c[3], c[4], c[5], c[6], c[7], c[8], c[9], c[10]))
    print(f"tensors={len(hdr)} lora_pairs={s} dense_block={dense}")

if __name__ == "__main__":
    main()
