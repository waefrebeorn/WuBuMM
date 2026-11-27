#!/usr/bin/env python3
"""spv_extract.py — pull the SPIR-V byte array out of a generated *_shader.h header.

Auditing a shader normally means reading the C header, which is a single line of hex and
floods a terminal. This writes the real .spv so it can go through spirv-dis and be checked
for the things that actually matter: LocalSize (is it a block per row or a thread per row?),
whether there is a shared array (is the reduction on chip?), and which storage class each
binding uses.

usage:
    python tools/spv_extract.py src/vulkan/rmsnorm_generic_shader.h build/rn_gen.spv
    python tools/spv_extract.py --audit src/vulkan/*_shader.h

--audit prints, per header, the workgroup size and whether a shared array exists, which is
enough to spot a thread-per-row norm without disassembling by hand.
"""
import re, subprocess, sys, pathlib, tempfile, shutil


def extract(header_path):
    """Return the SPIR-V bytes from a generated header, or None if it is not a byte array."""
    text = pathlib.Path(header_path).read_text(errors="ignore")
    brace = text.find("{")
    if brace < 0:
        return None
    toks = re.findall(r"0x([0-9a-fA-F]{2})", text[brace:])
    if not toks:
        return None
    return bytes(int(t, 16) for t in toks)


def audit(spv_bytes):
    """Disassemble in a temp file and pull out the facts worth knowing."""
    if not shutil.which("spirv-dis"):
        return {"error": "spirv-dis not on PATH"}
    with tempfile.NamedTemporaryFile(suffix=".spv", delete=False) as f:
        f.write(spv_bytes)
        tmp = f.name
    try:
        dis = subprocess.run(["spirv-dis", tmp], capture_output=True, text=True)
        text = dis.stdout
    finally:
        pathlib.Path(tmp).unlink(missing_ok=True)
    m = re.search(r"OpExecutionMode %main LocalSize (\d+) (\d+) (\d+)", text)
    shared = re.findall(r"OpTypeArray %(\w+) %uint_(\d+)", text)
    workgroup_arrays = len(re.findall(r"OpVariable %\S+ (?:Private|Workgroup)", text))
    return {
        "local_size": tuple(int(x) for x in m.groups()) if m else None,
        "has_shared_array": bool(shared),
        "arrays": shared[:4],
        "private_or_workgroup_vars": workgroup_arrays,
        "bytes": len(spv_bytes),
    }


def main(argv):
    if not argv:
        print(__doc__)
        return 1
    if argv[0] == "--audit":
        for h in argv[1:]:
            b = extract(h)
            if b is None:
                print(f"{pathlib.Path(h).name:44s} (no byte array)")
                continue
            a = audit(b)
            verdict = "?"
            ls = a.get("local_size")
            if ls:
                if ls[0] > 1 and a["has_shared_array"]:
                    verdict = "block-per-row (shared reduction) - good"
                elif ls[0] > 1 and not a["has_shared_array"]:
                    verdict = "no shared reduction - check for serial per-thread loop"
                else:
                    verdict = "LocalSize 1 - one thread per workgroup"
            print(f"{pathlib.Path(h).name:44s} LocalSize={ls} shared={a['has_shared_array']} "
                  f"({a['bytes']} B)  {verdict}")
        return 0
    if len(argv) != 2:
        print("usage: spv_extract.py <header.h> <out.spv> | --audit <headers...>")
        return 1
    b = extract(argv[0])
    if b is None:
        print("no byte array found in", argv[0])
        return 1
    pathlib.Path(argv[1]).write_bytes(b)
    print(f"wrote {len(b)} bytes to {argv[1]}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
