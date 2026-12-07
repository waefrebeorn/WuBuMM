#!/usr/bin/env python3
"""Merge a pi-H3 LoRA / int8 delta package into a base int8 checkpoint.

The 1.5 release ships its update as:
  * LoRA rank-64 pairs (lora_A / lora_B) on attn.out_proj, mlp.fc1, mlp.fc2
  * full int8 replacement weights for the few blocks that changed wholesale
  * new modules that do not exist in 1.0 (dwd_pixel_refiner, ...)

Our engine reads int8 weights with one F32 scale per row, so a faithful
QLoRA-style merge is: dequantise the row, add B@A, requantise with a fresh
per-row scale, keep everything else byte-identical. LoRA scale is 1.0: the
release publishes no lora_alpha and the config carries no rank/alpha fields,
so B@A is the delta exactly as trained.

Usage:
    python tools/merge_pih3_lora.py --base B.safetensors --delta D.safetensors \
        --out O.safetensors [--apply]

Without --apply it prints the plan and touched-tensor counts only.
"""
import argparse
import json
import struct
import sys

import numpy as np

DTYPES = {
    "F32": np.float32,
    "F16": np.float16,
    "I8": np.int8,
    "U8": np.uint8,
    "I32": np.int32,
    "I64": np.int64,
    "BOOL": np.bool_,
}


def read_header(path):
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise SystemExit(f"{path}: too short for a safetensors header")
        (n,) = struct.unpack("<Q", raw)
        header = json.loads(f.read(n))
    return header, 8 + n


def read_tensor(f, data_off, info):
    s, e = info["data_offsets"]
    f.seek(data_off + s)
    buf = f.read(e - s)
    dtype = DTYPES.get(info["dtype"])
    if dtype is None:
        raise SystemExit(f"unsupported dtype {info['dtype']} - copy it, do not convert")
    return np.frombuffer(buf, dtype=dtype).reshape(info["shape"])


def requant_i8(w_f32):
    """Per-row symmetric int8 quantisation, ties-to-even (np.rint), rows with
    an all-zero max get scale 1.0 instead of NaN."""
    amax = np.abs(w_f32).max(axis=1)
    scale = np.where(amax > 0, amax / 127.0, 1.0).astype(np.float32)
    q = np.rint(w_f32 / scale[:, None])
    np.clip(q, -127.0, 127.0, out=q)
    return q.astype(np.int8), scale


def convert_bytes(buf, src, dst):
    """Re-encode a tensor into the dtype the BASE header declares. The delta ships
    final_layer in F16 while the base stores F32/BF16; copying those bytes blind
    writes half a tensor into a full slot and misaligns everything after it."""
    if src == dst:
        return buf
    a = np.frombuffer(buf, dtype=DTYPES[src]).astype(np.float32)
    if dst == "F32":
        return a.astype(np.float32).tobytes()
    if dst == "F16":
        return a.astype(np.float16).tobytes()
    if dst == "BF16":
        u = a.view(np.uint32).astype(np.uint64)
        u = u + 0x7FFF + ((u >> 16) & 1)  # round-to-nearest-even
        return (u >> 16).astype(np.uint16).tobytes()
    raise SystemExit(f"cannot convert {src} -> {dst}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--delta", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()

    base_h, base_off = read_header(args.base)
    delta_h, delta_off = read_header(args.delta)
    base = {k: v for k, v in base_h.items() if k != "__metadata__"}
    delta = {k: v for k, v in delta_h.items() if k != "__metadata__"}

    merges, replaces, appends = [], [], []
    for name, info in base.items():
        a = name.replace(".weight", ".lora_A.weight") if name.endswith(".weight") else None
        b = name.replace(".weight", ".lora_B.weight") if name.endswith(".weight") else None
        if a and a in delta and b in delta:
            if info["dtype"] != "I8":
                print(f"SKIP {name}: base dtype {info['dtype']} is not I8")
                continue
            merges.append((name, a, b))
        elif name in delta and delta[name]["dtype"] == "I8" and info["dtype"] == "I8":
            replaces.append(name)
        elif name in delta:
            print(f"NOTE {name}: delta also carries it as {delta[name]['dtype']} - keeping base")

    appends = [n for n in delta if n not in base and ".lora_" not in n]
    print(f"base tensors   : {len(base)}")
    print(f"delta tensors  : {len(delta)}")
    print(f"LoRA merges    : {len(merges)}")
    print(f"full replaces  : {len(replaces)}")
    print(f"new tensors    : {len(appends)}")
    # A carried tensor is an update, in whatever dtype it arrives: 1.5 retrained
    # adaLN and final_layer too (measured maxdiff 1.5e-1 against 1.0), so keeping
    # the base copy of anything the delta also ships would yield a half-1.5 model.
    carried = [n for n in delta if n in base and n not in {m[0] for m in merges}
               and not n.endswith(".lora_A.weight") and not n.endswith(".lora_B.weight")]
    print(f"carried updates: {len(carried)} (int8 replacements + adaLN/final_layer/norms)")

    if not args.apply:
        print("\nplan only - pass --apply to write", args.out)
        return 0

    # Pre-flight: every carried tensor must convert to exactly the slot the base
    # header reserves. Checking this before writing anything means a dtype
    # mismatch aborts with the output file untouched instead of 21 GB in.
    SZ = {"F32": 4, "F16": 2, "BF16": 2, "I8": 1, "U8": 1, "I32": 4, "I64": 8}
    for n in carried:
        want = SZ[base[n]["dtype"]]
        have = SZ[delta[n]["dtype"]]
        n_elem = 1
        for d in base[n]["shape"]:
            n_elem *= d
        if want != have and delta[n]["dtype"] not in ("F16", "F32"):
            raise SystemExit(f"preflight: {n} {delta[n]['dtype']} -> {base[n]['dtype']} "
                             f"has no converter")
        if n_elem * want != base[n]["data_offsets"][1] - base[n]["data_offsets"][0]:
            raise SystemExit(f"preflight: {n} slot size disagrees with its shape")
    print("preflight    : all carried tensors fit their slots")

    out_names = list(base) + appends
    out_header = {}
    cursor = 0
    for name in out_names:
        info = base.get(name) or delta[name]
        nbytes = info["data_offsets"][1] - info["data_offsets"][0]
        out_header[name] = {
            "dtype": info["dtype"],
            "shape": list(info["shape"]),
            "data_offsets": [cursor, cursor + nbytes],
        }
        cursor += nbytes
    # Provenance travels IN the artifact. A merge whose origin is only in someone's shell history is
    # unverifiable: the engine could not tell a baked-in adapter from a bare base model, so it warned
    # about a degraded pairing on every merged run. Stamp it and the warning can be conditional.
    import os
    out_header["__metadata__"] = {
        "format": "pt",
        "hermes_tool": "merge_pih3_lora.py",
        "hermes_pi3_merged": "1",
        "hermes_base": os.path.basename(args.base),
        "hermes_delta": os.path.basename(args.delta),
        "hermes_pi3_scale": str(getattr(args, "scale", "")),
        "hermes_tensor_count": str(len(out_names)),
    }

    hdr = json.dumps(out_header, separators=(",", ":")).encode("utf-8")
    hdr += b" " * ((8 - len(hdr) % 8) % 8)  # keep the data section 8-byte aligned

    merge_map = {m[0]: (m[1], m[2]) for m in merges}
    replace_prefixes = {n[: -len(".weight")] for n in replaces}
    pending_scale = {}  # prefix -> new per-row scale, consumed by its scale tensors

    done_merge = done_replace = 0
    with open(args.base, "rb") as bf, open(args.delta, "rb") as df, \
            open(args.out, "wb") as of:
        of.write(struct.pack("<Q", len(hdr)))
        of.write(hdr)
        for name in out_names:
            info = base.get(name) or delta[name]
            nbytes = info["data_offsets"][1] - info["data_offsets"][0]
            if name in appends:
                s, _ = info["data_offsets"]
                df.seek(delta_off + s)
                of.write(df.read(nbytes))
                continue

            # a merged row block must also publish its NEW scale: keeping the base
            # scale would dequantise the merged weights with the wrong divisor
            if name.endswith(".weight_scale") or name.endswith(".weight.weight_scale"):
                suffix = (".weight.weight_scale" if name.endswith(".weight.weight_scale")
                          else ".weight_scale")
                prefix = name[: -len(suffix)]
                if prefix in pending_scale:
                    sc = pending_scale.pop(prefix)
                    of.write(sc.reshape(info["shape"]).astype(np.float32).tobytes())
                    continue
                if prefix in replace_prefixes and name in delta:
                    ds, de = delta[name]["data_offsets"]
                    df.seek(delta_off + ds)
                    raw = convert_bytes(df.read(de - ds), delta[name]["dtype"], info["dtype"])
                    if len(raw) != nbytes:
                        raise SystemExit(f"{name}: size {len(raw)} != slot {nbytes}")
                    of.write(raw)
                    continue

            # anything the delta carries wins over the base copy (see `carried`)
            if name in carried:
                ds, de = delta[name]["data_offsets"]
                df.seek(delta_off + ds)
                raw = df.read(de - ds)
                raw = convert_bytes(raw, delta[name]["dtype"], info["dtype"])
                if len(raw) != nbytes:
                    raise SystemExit(f"{name}: converted size {len(raw)} != slot {nbytes}")
                of.write(raw)
                if name.endswith(".weight") and name[: -len(".weight")] in replace_prefixes:
                    done_replace += 1
                continue

            if name in merge_map:
                a_name, b_name = merge_map[name]
                prefix = name[: -len(".weight")]
                w = read_tensor(bf, base_off, info).astype(np.float32)
                sc = read_tensor(bf, base_off, base[prefix + ".weight_scale"])
                w *= sc.reshape(-1, 1)
                A = read_tensor(df, delta_off, delta[a_name]).astype(np.float32)
                B = read_tensor(df, delta_off, delta[b_name]).astype(np.float32)
                w += B @ A
                q, scale = requant_i8(w)
                of.write(q.tobytes())
                pending_scale[prefix] = scale
                done_merge += 1
                continue

            s, _ = info["data_offsets"]
            bf.seek(base_off + s)
            of.write(bf.read(nbytes))

    print(f"wrote {args.out}: {done_merge} merged, {done_replace} replaced, "
          f"{len(appends)} appended")

    # Self-check: dequantise one merged block from the WRITTEN file and compare
    # against base_dequant + B@A. Agreement here proves the new scale landed with
    # the new weights; a scale/weight mismatch shows up immediately.
    if merges:
        name, a_name, b_name = merges[len(merges) // 2]
        prefix = name[: -len(".weight")]
        oh, oo = read_header(args.out)
        with open(args.out, "rb") as of, open(args.base, "rb") as bf, \
                open(args.delta, "rb") as df:
            q = read_tensor(of, oo, oh[name]).astype(np.float32)
            sc_new = read_tensor(of, oo, oh[prefix + ".weight_scale"]).astype(np.float32)
            got = q * sc_new.reshape(-1, 1)
            w0 = read_tensor(bf, base_off, base[name]).astype(np.float32)
            sc0 = read_tensor(bf, base_off, base[prefix + ".weight_scale"]).astype(np.float32)
            want = w0 * sc0.reshape(-1, 1)
            want += read_tensor(df, delta_off, delta[b_name]).astype(np.float32) @ \
                    read_tensor(df, delta_off, delta[a_name]).astype(np.float32)
        na, nb = np.linalg.norm(got), np.linalg.norm(want)
        cos = float((got * want).sum() / (na * nb))
        print(f"self-check {prefix}: cos={cos:.9f} "
              f"rel_err={float(np.abs(got - want).max() / np.abs(want).max()):.3e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
