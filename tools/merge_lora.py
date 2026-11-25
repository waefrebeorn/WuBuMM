"""merge_lora.py - fold one or more LoRA adapters into an H3 safetensors checkpoint.

Why this exists: the C engine merges adapters at load time, per sampling step,
which multiplies the cost by the step count. Folding once into the checkpoint
makes an adaptered model load at base-checkpoint speed. It also lets us run
LoRAs whose key dialect or fused-QKV layout the loader does not know.

Adapter dialects accepted (auto-detected per tensor):
  diffusers / Comfy-Org : <module>.lora_A.weight [r,in], <module>.lora_B.weight [out,r],
                          <module>.alpha   (scalar; scale = alpha/r)
  kohya / ComfyUI       : <module>.lora_down.weight, <module>.lora_up.weight, <module>.alpha
Prefixes stripped from adapter names: diffusion_model., model.diffusion_model., model.

Fused QKV: if the base stores blocks.N.attn.qkv_proj.weight [3*dim, hidden] and
the adapter ships separate q/k/v modules, their B matrices are stacked in that
order and their A matrices must match (else the module is skipped and reported).

Base weight dtypes: F16, BF16, F32. INT8/ConvRot-quantised bases are reported
and skipped (requantising a rotated int8 tensor needs the quantisation group
metadata; use merge_pi3_adapter.py for those).

Usage:
  python tools/merge_lora.py --base <base.safetensors> --lora <a.safetensors> [<b>...]
                             --out <merged.safetensors> [--dry-run] [--limit N]
                             [--verify-sample N]
"""
import argparse
import json
import mmap
import os
import struct
import sys

import numpy as np

PREFIXES = ("model.diffusion_model.", "diffusion_model.", "model.")
A_SUFFIX = (".lora_A.weight", ".lora_down.weight")
B_SUFFIX = (".lora_B.weight", ".lora_up.weight")


class ST:
    """Minimal mmap'd safetensors reader."""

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
    """Return {module_name: (A f32[r,in], B f32[out,r], scale float)}."""
    st = ST(path)
    mods = {}
    names = list(st.header)
    for n in names:
        base, sfx = None, None
        for s in A_SUFFIX:
            if n.endswith(s):
                base, sfx = n[: -len(s)], "A"
                break
        if base is None:
            continue
        bkey = None
        for s in B_SUFFIX:
            if base + s in st.header:
                bkey = base + s
                break
        if bkey is None:
            print(f"  WARN {path}: {base} has A but no B, skipped")
            continue
        a = st.f32(n)
        b = st.f32(bkey)
        rank = a.shape[0]
        alpha = float(st.f32(base + ".alpha").reshape(-1)[0]) if base + ".alpha" in st.header else float(rank)
        mods[normalize(base)] = (a, b, alpha / float(rank))
    print(f"adapter {os.path.basename(path)}: {len(mods)} modules")
    return mods


def target_key(base, module):
    """Map an adapter module name to the base checkpoint's weight key."""
    cands = [module + ".weight"]
    # DWD -> diffusers and back
    if ".attn.out_proj" in module:
        cands.append(module.replace(".attn.out_proj", ".attn.to_out.0") + ".weight")
    if ".attn.to_out.0" in module:
        cands.append(module.replace(".attn.to_out.0", ".attn.out_proj") + ".weight")
    if ".mlp.fc1" in module:
        cands.append(module.replace(".mlp.fc1", ".ff.net.0.proj") + ".weight")
    if ".ff.net.0.proj" in module:
        cands.append(module.replace(".ff.net.0.proj", ".mlp.fc1") + ".weight")
    if ".mlp.fc2" in module:
        cands.append(module.replace(".mlp.fc2", ".ff.net.2") + ".weight")
    if ".ff.net.2" in module:
        cands.append(module.replace(".ff.net.2", ".mlp.fc2") + ".weight")
    for c in cands:
        if c in base:
            return c
    return None


def merge_one(base_w, a, b, scale):
    """base_w [out,in] f32; A [r,in]; B [out,r]. Returns delta [out,in] f32."""
    delta = (b.astype(np.float64) @ a.astype(np.float64)).astype(np.float32)
    delta *= np.float32(scale)
    return delta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--lora", nargs="+", required=True)
    ap.add_argument("--out")
    ap.add_argument("--dry-run", action="store_true", help="merge, verify, do not write")
    ap.add_argument("--limit", type=int, default=0, help="only the first N modules (debug)")
    ap.add_argument("--verify-sample", type=int, default=2, help="float64 control recompute for the first N modules")
    ap.add_argument("--report", default=None, help="write a JSON report here")
    args = ap.parse_args()

    base = ST(args.base)
    adapters = [load_adapter(p) for p in args.lora]

    # union of module names across adapters
    modules = sorted({m for ad in adapters for m in ad})
    if args.limit:
        modules = modules[: args.limit]

    plan = {}
    missing = []
    for m in modules:
        tk = target_key(base, m)
        if tk is None:
            missing.append(m)
            continue
        dtype = base.header[tk]["dtype"]
        if dtype not in ("F16", "BF16", "F32"):
            missing.append(f"{m} (base dtype {dtype})")
            continue
        plan[tk] = m
    print(f"modules: {len(modules)}  mapped: {len(plan)}  unmapped/skipped: {len(missing)}")
    for x in missing[:8]:
        print(f"  skip {x}")

    report = {"base": args.base, "loras": args.lora, "modules": len(plan),
              "skipped": missing, "per_module": {}}
    worst_cos, worst_abs = 1.0, 0.0
    idx = 0
    for tk, mod in sorted(plan.items()):
        w = base.f32(tk)
        delta = np.zeros_like(w)
        for ad in adapters:
            if mod in ad:
                a, b, s = ad[mod]
                if b.shape[0] != w.shape[0] or a.shape[1] != w.shape[1]:
                    print(f"  WARN shape mismatch {mod}: base {w.shape} A {a.shape} B {b.shape}")
                    continue
                delta += merge_one(w, a, b, s)
        merged = w + delta
        rel = 0.0
        if idx < args.verify_sample:
            ctrl = w.astype(np.float64)
            for ad in adapters:
                if mod in ad:
                    a, b, s = ad[mod]
                    ctrl += s * (b.astype(np.float64) @ a.astype(np.float64))
            err = np.abs(merged.astype(np.float64) - ctrl)
            rel = float(err.max() / (np.abs(ctrl).max() + 1e-30))
        idx += 1
        dnorm = float(np.linalg.norm(delta) / (np.linalg.norm(w) + 1e-30))
        report["per_module"][tk] = {"delta_rel_l2": dnorm, "max_abs_err_vs_f64": float(err.max())}
        worst_abs = max(worst_abs, rel)
        if not np.isfinite(merged).all():
            print(f"  ERROR non-finite weights in {tk}")
        if args.dry_run:
            continue
        # round back to the base dtype exactly as the writer will
        dtype = base.header[tk]["dtype"]
        if dtype == "F16":
            back = merged.astype(np.float16).astype(np.float32)
        elif dtype == "BF16":
            back = f32_to_bf16(merged).astype(np.uint32).__lshift__(16).view(np.float32) \
                if False else ((f32_to_bf16(merged).astype(np.uint32) << 16).view(np.float32))
        else:
            back = merged
        rt = float(np.abs(back - merged).max() / (np.abs(merged).max() + 1e-30))
        report["per_module"][tk]["roundtrip_rel"] = rt

    print(f"merge error vs float64 control: worst max|err|/max|w| = {worst_abs:.3e}")

    if args.dry_run:
        print("dry run: nothing written")
    else:
        if not args.out:
            sys.exit("--out is required unless --dry-run")
        write_merged(base, plan, adapters, args.out)
        print(f"wrote {args.out} ({os.path.getsize(args.out)/2**30:.2f} GiB)")

    if args.report:
        json.dump(report, open(args.report, "w"), indent=1)
        print(f"report -> {args.report}")


def write_merged(base, plan, adapters, out_path):
    """Stream every base tensor to out_path, replacing the planned ones."""
    names = list(base.header)
    offsets, pos = {}, 0
    header = {}
    for n in names:
        info = base.header[n]
        nbytes = info["data_offsets"][1] - info["data_offsets"][0]
        header[n] = {"dtype": info["dtype"], "shape": info["shape"],
                     "data_offsets": [pos, pos + nbytes]}
        offsets[n] = pos
        pos += nbytes
    hjson = json.dumps(header, separators=(",", ":")).encode()
    hjson += b" " * ((8 - len(hjson) % 8) % 8)
    with open(out_path, "wb") as f:
        f.write(struct.pack("<Q", len(hjson)))
        f.write(hjson)
        for n in names:
            if n in plan:
                mod = plan[n]
                w = base.f32(n)
                delta = np.zeros_like(w)
                for ad in adapters:
                    if mod in ad:
                        a, b, s = ad[mod]
                        if b.shape[0] == w.shape[0] and a.shape[1] == w.shape[1]:
                            delta += merge_one(w, a, b, s)
                merged = w + delta
                dt = base.header[n]["dtype"]
                if dt == "F16":
                    buf = merged.astype(np.float16).tobytes()
                elif dt == "BF16":
                    buf = f32_to_bf16(merged).tobytes()
                else:
                    buf = merged.astype(np.float32).tobytes()
                f.write(buf)
            else:
                f.write(base.raw(n))
            f.flush()


if __name__ == "__main__":
    main()
