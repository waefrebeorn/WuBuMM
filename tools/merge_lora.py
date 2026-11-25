"""merge_lora.py - fold one or more LoRA adapters into an H3 safetensors checkpoint.

Why: the C engine applies adapters at load time, per sampling step, which
multiplies the cost by the step count. Folding once makes an adaptered model load
at base-checkpoint speed, and it is the only way to use adapters whose key
dialect or fused-QKV layout the runtime loader does not know.

Adapter dialects (auto-detected per tensor):
  diffusers / Comfy-Org : <module>.lora_A.weight [r,in], .lora_B.weight [out,r]
  kohya / ComfyUI       : <module>.lora_down.weight,  .lora_up.weight
  optional <module>.alpha -> scale = alpha / r, else 1.0
Prefixes stripped: model.diffusion_model., diffusion_model., transformer., model.

Target mapping (this checkpoint family stores FUSED qkv):
  .attn.to_q / .attn.to_k / .attn.to_v -> .attn.qkv_proj.weight, row block 0/1/2
  .attn.to_out.0                       -> .attn.out_proj.weight
  .ff.net.0.proj                       -> .mlp.fc1.weight
  .ff.net.2                            -> .mlp.fc2.weight
  anything else                        -> <module>.weight if the base has it
Separate q/k/v adapters are folded into their row block of the fused weight,
which is exact even when the three A matrices differ.

Base dtypes: F16, BF16, F32. INT8/ConvRot bases are reported and skipped
(requantising a rotated int8 tensor needs the quantisation metadata; use
merge_pi3_adapter.py for those).

Usage:
  python tools/merge_lora.py --base <base.safetensors> --lora <a> [<b> ...]
                             [--out <merged.safetensors>] [--dry-run]
                             [--limit N] [--verify-sample N] [--report <json>]
"""
import argparse
import json
import mmap
import os
import struct
import sys

import numpy as np

PREFIXES = ("model.diffusion_model.", "diffusion_model.", "transformer.", "model.")
A_SUFFIX = (".lora_A.weight", ".lora_down.weight")
B_SUFFIX = (".lora_B.weight", ".lora_up.weight")


class ST:
    def __init__(self, path):
        self.path = path
        self.f = open(path, "rb")
        n = struct.unpack("<Q", self.f.read(8))[0]
        self.header = json.loads(self.f.read(n))
        self.meta = self.header.pop("__metadata__", None)
        self.base = 8 + n
        self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)

    def __contains__(self, name):
        return name in self.header

    def raw(self, name):
        s, e = self.header[name]["data_offsets"]
        return self.mm[self.base + s:self.base + e]

    def f32(self, name):
        info = self.header[name]
        dt = info["dtype"]
        buf = self.raw(name)
        if dt == "F32":
            a = np.frombuffer(buf, np.float32)
        elif dt == "F16":
            a = np.frombuffer(buf, np.float16).astype(np.float32)
        elif dt == "BF16":
            a = (np.frombuffer(buf, np.uint16).astype(np.uint32) << 16).view(np.float32)
        else:
            raise ValueError(f"{name}: dtype {dt} is not a float weight")
        return a.reshape(info["shape"]).astype(np.float32, copy=False)


def f32_to_bf16(x):
    u = x.astype(np.float32).view(np.uint32).copy()
    u += 0x7FFF + ((u >> 16) & 1)
    return (u >> 16).astype(np.uint16)


def normalize(name):
    for p in PREFIXES:
        if name.startswith(p):
            return name[len(p):]
    return name


def load_adapter(path):
    """{module: (A[r,in], B[out,r], scale)}"""
    st = ST(path)
    mods = {}
    for n in list(st.header):
        base = None
        for s in A_SUFFIX:
            if n.endswith(s):
                base = n[: -len(s)]
                break
        if base is None:
            continue
        bkey = None
        for s in B_SUFFIX:
            if base + s in st.header:
                bkey = base + s
                break
        if bkey is None:
            print(f"  WARN {os.path.basename(path)}: {base} has A but no B, skipped")
            continue
        a = st.f32(n)
        b = st.f32(bkey)
        rank = a.shape[0]
        alpha = float(st.f32(base + ".alpha").reshape(-1)[0]) if base + ".alpha" in st.header else float(rank)
        mods[normalize(base)] = (a, b, alpha / float(rank))
    print(f"adapter {os.path.basename(path)}: {len(mods)} modules")
    return mods


def norm_block(module):
    """diffusers uses transformer_blocks.N, this checkpoint uses blocks.N."""
    if module.startswith("transformer_blocks."):
        return "blocks." + module[len("transformer_blocks."):]
    return module


def resolve(base, module):
    """-> (base_key, row_offset, rows) or None. rows=0 means 'whole tensor'."""
    module = norm_block(module)
    tail = module.rsplit(".", 1)[-1]
    if tail in ("to_q", "to_k", "to_v"):
        blk = module[: -len(".attn." + tail)]
        key = blk + ".attn.qkv_proj.weight"
        if key in base:
            total = base.header[key]["shape"][0]
            rows = total // 3
            off = {"to_q": 0, "to_k": 1, "to_v": 2}[tail] * rows
            return key, off, rows
    cand = {".attn.to_out.0": ".attn.out_proj", ".ff.net.0.proj": ".mlp.fc1",
            ".ff.net.2": ".mlp.fc2"}
    for dl, dwd in cand.items():
        if module.endswith(dl):
            key = module[: -len(dl)] + dwd + ".weight"
            if key in base:
                return key, 0, 0
    key = module + ".weight"
    if key in base:
        return key, 0, 0
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--lora", nargs="+", required=True)
    ap.add_argument("--out")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--verify-sample", type=int, default=2)
    ap.add_argument("--report")
    args = ap.parse_args()

    base = ST(args.base)
    adapters = [load_adapter(p) for p in args.lora]
    modules = sorted({m for ad in adapters for m in ad})
    if args.limit:
        modules = modules[: args.limit]

    # base_key -> list of (module, off, rows)
    plan, missing, shape_bad = {}, [], []
    for m in modules:
        r = resolve(base, m)
        if r is None:
            missing.append(m)
            continue
        key, off, rows = r
        dtype = base.header[key]["dtype"]
        if dtype not in ("F16", "BF16", "F32"):
            missing.append(f"{m} (base dtype {dtype})")
            continue
        shp = base.header[key]["shape"]
        bad = False
        for ad in adapters:
            if m in ad:
                a, b, sc = ad[m]
                n = rows or b.shape[0]
                if b.shape[0] != n or a.shape[1] != shp[1] or (rows and off + n > shp[0]):
                    shape_bad.append(f"{m}: base {shp} vs B{b.shape} A{a.shape}")
                    bad = True
        if bad:
            continue
        plan.setdefault(key, []).append((m, off, rows))

    print(f"modules {len(modules)}  mapped {sum(len(v) for v in plan.values())} into "
          f"{len(plan)} base tensors  unmapped {len(missing)}  shape-mismatch {len(shape_bad)}")
    for x in missing[:6]:
        print("  unmapped", x)
    for x in shape_bad[:6]:
        print("  shape", x)

    report = {"base": args.base, "loras": args.lora, "tensors": len(plan), "skipped": missing,
              "shape_mismatch": shape_bad,
              "per_tensor": {}}
    worst = 0.0
    idx = 0
    for key, contribs in sorted(plan.items()):
        w = base.f32(key)
        delta = np.zeros_like(w)
        for m, off, rows in contribs:
            for ad in adapters:
                if m not in ad:
                    continue
                a, b, s = ad[m]
                n = rows or w.shape[0]
                if b.shape[0] != n or a.shape[1] != w.shape[1]:
                    print(f"  WARN shape {m}: want {n}x{w.shape[1]} got B{b.shape} A{a.shape}")
                    continue
                d = (b.astype(np.float64) @ a.astype(np.float64)).astype(np.float32) * np.float32(s)
                delta[off:off + n] += d
        merged = w + delta
        if idx < args.verify_sample:
            ctrl = w.astype(np.float64)
            for m, off, rows in contribs:
                for ad in adapters:
                    if m in ad:
                        a, b, s = ad[m]
                        n = rows or w.shape[0]
                        if b.shape[0] == n and a.shape[1] == w.shape[1]:
                            ctrl[off:off + n] += s * (b.astype(np.float64) @ a.astype(np.float64))
            err = np.abs(merged.astype(np.float64) - ctrl)
            rel = float(err.max() / (np.abs(ctrl).max() + 1e-30))
            worst = max(worst, rel)
            report["per_tensor"][key] = {"max_abs_err_vs_f64": float(err.max()), "rel": rel}
        idx += 1

    print(f"float64 control on first {min(args.verify_sample, len(plan))} tensors: worst rel {worst:.2e}")
    if args.dry_run:
        print("dry run: nothing written")
    else:
        if not args.out:
            sys.exit("--out required unless --dry-run")
        write_merged(base, plan, adapters, args.out)
        print(f"wrote {args.out} ({os.path.getsize(args.out)/2**30:.2f} GiB)")
    if args.report:
        json.dump(report, open(args.report, "w"), indent=1)
        print("report ->", args.report)


def write_merged(base, plan, adapters, out_path):
    names = list(base.header)
    header, pos = {}, 0
    for n in names:
        info = base.header[n]
        nbytes = info["data_offsets"][1] - info["data_offsets"][0]
        header[n] = {"dtype": info["dtype"], "shape": info["shape"],
                     "data_offsets": [pos, pos + nbytes]}
        pos += nbytes
    hjson = json.dumps(header, separators=(",", ":")).encode()
    hjson += b" " * ((8 - len(hjson) % 8) % 8)
    with open(out_path, "wb") as f:
        f.write(struct.pack("<Q", len(hjson)))
        f.write(hjson)
        for n in names:
            if n in plan:
                w = base.f32(n)
                delta = np.zeros_like(w)
                for m, off, rows in plan[n]:
                    for ad in adapters:
                        if m in ad:
                            a, b, s = ad[m]
                            k = rows or w.shape[0]
                            if b.shape[0] == k and a.shape[1] == w.shape[1]:
                                delta[off:off + k] += ((b.astype(np.float64) @ a.astype(np.float64))
                                                       .astype(np.float32) * np.float32(s))
                merged = w + delta
                dt = base.header[n]["dtype"]
                if dt == "F16":
                    f.write(merged.astype(np.float16).tobytes())
                elif dt == "BF16":
                    f.write(f32_to_bf16(merged).tobytes())
                else:
                    f.write(merged.astype(np.float32).tobytes())
            else:
                f.write(base.raw(n))


if __name__ == "__main__":
    main()
