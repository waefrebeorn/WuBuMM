#!/usr/bin/env python3
"""tae_topology.py — reconstruct the TAE decoder module sequence from the checkpoint alone.

The reference (h3_tae.py, following ComfyUI's TAESD blocks) builds the decoder by index:
an index present with "conv.0.weight" is a _Block, an index present with only "weight" is a
plain 3x3 conv, and a MISSING index becomes _Clamp at 0, ReLU at 2, and Upsample(2) elsewhere.

This does the same walk but checks channel continuity as it goes, so a checkpoint whose shapes
do not chain is caught before any C11 is written.

usage: python tools/tae_topology.py C:/AI_NVMe/models/taeh3.safetensors
"""
import json, struct, sys, pathlib


def load_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


def main(path):
    hdr, data_start = load_header(path)
    modules = {}
    for k, v in hdr.items():
        if k == "__metadata__":
            continue
        parts = k.split(".")
        # Two layouts exist in the wild: bare indices ("3.conv.0.weight", what Kijai ships)
        # and prefixed ("decoder.3.conv.0.weight", what the standalone decoder file uses).
        if parts[0] == "decoder":
            parts = parts[1:]
        if not parts or not parts[0].isdigit():
            continue
        rel = ".".join(parts[1:])
        # A variant stores the channel-mixing conv as "conv.weight"; normalise the name so
        # the walker sees one shape rather than crashing on a key it did not expect.
        if rel == "conv.weight":
            rel = "weight"
        modules.setdefault(int(parts[0]), {})[rel] = v

    top = max(modules)
    print(f"{pathlib.Path(path).name}: {len(modules)} decoder indices, 0..{top}, "
          f"present {sorted(modules)}")
    missing = [i for i in range(top + 1) if i not in modules]
    print(f"missing indices (become Clamp@0 / ReLU@2 / Upsample(2)): {missing}")
    print()

    chan = None          # channels produced so far
    spatial = 1          # relative upscale
    ok = True
    for i in range(top + 1):
        e = modules.get(i)
        if e is None:
            if i == 0:
                print(f"  {i:2d}  Clamp      tanh(x/3)*3                    -> {chan} ch, {spatial}x")
            elif i == 2:
                print(f"  {i:2d}  ReLU                                     -> {chan} ch, {spatial}x")
            else:
                spatial *= 2
                print(f"  {i:2d}  Upsample   x2 (nearest)                   -> {chan} ch, {spatial}x")
            continue

        if "conv.0.weight" in e:
            sh = e["conv.0.weight"]["shape"]      # [out, in, 3, 3]
            n_out, n_in = sh[0], sh[1]
            skip = e.get("skip.weight")
            skipl = "1x1 skip" if skip else ("identity skip" if n_in == n_out else "NO SKIP")
            mark = ""
            if chan is not None and n_in != chan:
                mark = f"  <-- MISMATCH: incoming {chan}, block wants {n_in}"
                ok = False
            print(f"  {i:2d}  Block      {n_in}->{n_out} 3x3 x3 + {skipl:14s} -> {n_out} ch, {spatial}x{mark}")
            chan = n_out
        else:
            sh = e["weight"]["shape"]
            n_out, n_in = sh[0], sh[1]
            k = sh[2] if len(sh) > 2 else 1
            mark = ""
            if chan is not None and n_in != chan:
                mark = f"  <-- MISMATCH: incoming {chan}, conv wants {n_in}"
                ok = False
            bias = "+bias" if "bias" in e else ""
            print(f"  {i:2d}  Conv       {n_in}->{n_out} {k}x{k} {bias:6s}               -> {n_out} ch, {spatial}x{mark}")
            chan = n_out

    print()
    print(f"output: {chan} channels at {spatial}x relative scale")
    if chan and chan % 3 == 0:
        print(f"  {chan} = 3 RGB x {chan // 3}  (packed frames, matching the reference's packing)")
    print(f"chain consistent: {ok}")
    if not ok:
        print("\nMISMATCH means this checkpoint does not chain under the plain reference builder.")
        print("Either it is a variant whose decoder expects encoder-side features, or the")
        print("sequence needs an extra up/down step. Resolve before writing the C11 module.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1
                  else "C:/AI_NVMe/models/taeh3.safetensors"))
