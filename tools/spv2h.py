#!/usr/bin/env python3
"""spv2h.py — embed a SPIR-V binary as a C header (uint32 words + byte size).

Matches the existing generated form used by src/vulkan/*_shader.h:

    static const uint32_t <name>_shader[] = { 0x07230203, ... };
    static const uint32_t <name>_shader_size = <bytes>;

Usage:
    python tools/spv2h.py shaders/gemm_coopmat_i8.spv src/vulkan/gemm_coopmat_i8_shader.h
"""
import sys
import struct
from pathlib import Path


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    spv, out = Path(sys.argv[1]), Path(sys.argv[2])
    blob = spv.read_bytes()
    if len(blob) % 4 != 0:
        print(f"ERROR: {spv} length {len(blob)} is not a multiple of 4")
        return 1
    if blob[:4] != b"\x03\x02\x23\x07":
        print("ERROR: not a SPIR-V module (bad magic)")
        return 1
    words = struct.unpack(f"<{len(blob) // 4}I", blob)
    name = spv.stem
    lines = [f"// Auto-generated from {spv.name} — do not edit", ""]
    lines.append(f"static const uint32_t {name}_shader[] = {{")
    for i in range(0, len(words), 8):
        lines.append("    " + ", ".join(f"0x{w:08x}" for w in words[i:i + 8]) + ",")
    lines.append("};")
    lines.append(f"static const size_t {name}_shader_size = sizeof({name}_shader);")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out} ({len(blob)} bytes, {len(words)} words)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
