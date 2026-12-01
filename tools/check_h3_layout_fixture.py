#!/usr/bin/env python3
"""Check WuBuMM H3 constants against the golden layout fixture — by reading the C, not the JSON.

Fixture: reference/mlx-serve/src/fixtures/minimax_h3_layout.json
Golden values were dumped from ComfyUI's own comfy/ldm/minimax/model.py.

An earlier version of this script compared the fixture to itself: every assertion read `c[...]` from
that same JSON, and its `define()` source-parsing helper was never called. It therefore passed no
matter what the engine contained. This version parses the constants out of the sources that actually
execute, and fails when one cannot be found (an unparsed constant is a failed check, not a skip):

  * h3vk2_safetensors_v2.c — the MiniMax-H3 path: frame_per_token, frame_rescale, spatial scale
  * src/wubumm_h3_pack.c    — packed-layout builder: frame table, rescale, spatial scale
  * src/h3vk2_sched.c       — the paired-sigma shift formula the schedule applies

The sigma curve is recomputed from that formula and diffed against every fixture row, so the
transcription is checked rather than restated.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "reference" / "mlx-serve" / "src" / "fixtures" / "minimax_h3_layout.json"
V2 = ROOT / "h3vk2_safetensors_v2.c"
PACK_C = ROOT / "src" / "wubumm_h3_pack.c"
SCHED_C = ROOT / "src" / "h3vk2_sched.c"

failures: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"{'PASS' if ok else 'FAIL'}  {name:26s} {detail}")
    if not ok:
        failures.append(name)


def read(path: Path) -> str:
    if not path.exists():
        print(f"FAIL  missing source {path.relative_to(ROOT)}")
        raise SystemExit(1)
    return path.read_text(encoding="utf-8", errors="replace")


def find(pattern: str, text: str, what: str) -> re.Match[str]:
    m = re.search(pattern, text)
    if not m:
        print(f"FAIL  {what}: pattern not found ({pattern})")
        raise SystemExit(1)
    return m


fx = json.loads(FIX.read_text(encoding="utf-8"))
c = fx["constants"]
v2 = read(V2)
pack_c = read(PACK_C)
sched = read(SCHED_C)

# ---- frame table --------------------------------------------------------------------------
m = find(r"frame_per_token\[5\]\s*=\s*\{([^}]*)\}", v2, "v2 frame_per_token")
v2_vals = [float(x) for x in m.group(1).replace(" ", "").split(",") if x]
check("v2 frame_per_token", v2_vals == [float(x) for x in c["FRAME_PER_TOKEN"]],
      f"{v2_vals} vs fixture {c['FRAME_PER_TOKEN']}")

m = find(r"k_frames_per_latent\[5\]\s*=\s*\{([^}]*)\}", pack_c, "packer frame table")
pack_vals = [int(x) for x in m.group(1).replace(" ", "").split(",") if x]
check("packer frame table", [float(x) for x in pack_vals] == [float(x) for x in c["FRAME_PER_TOKEN"]],
      f"{pack_vals} vs fixture {c['FRAME_PER_TOKEN']}")

# ---- temporal rescale ---------------------------------------------------------------------
m = find(r"frame_rescale\s*=\s*([0-9.]+)\s*/\s*([0-9.]+)", v2, "v2 frame_rescale")
v2_rescale = float(m.group(1)) / float(m.group(2))
check("v2 frame_rescale", abs(v2_rescale - c["FRAME_RESCALE"]) < 1e-12,
      f"{v2_rescale!r} vs fixture {c['FRAME_RESCALE']!r}")

m = find(r"#define\s+PACK_ROPE_FRAME_RESCALE\s+\(([0-9.]+)\s*/\s*([0-9.]+)\)", pack_c, "packer rescale")
pack_rescale = float(m.group(1)) / float(m.group(2))
check("packer frame_rescale", abs(pack_rescale - c["FRAME_RESCALE"]) < 1e-12,
      f"{pack_rescale!r} vs fixture {c['FRAME_RESCALE']!r}")

# ---- spatial scale (CANVAS_MULTIPLE) ------------------------------------------------------
hpos_parts = v2.split("hpos[i] =", 1)
if len(hpos_parts) < 2:
    print("FAIL  v2 spatial scale: `hpos[i] =` not found")
    failures.append("v2 spatial scale")
else:
    m = find(r"\*\s*([0-9.]+);", hpos_parts[1], "v2 spatial scale")
    check("v2 spatial scale", float(m.group(1)) == float(c["CANVAS_MULTIPLE"]),
          f"{m.group(1)} vs fixture {c['CANVAS_MULTIPLE']}")

check("packer spatial scale", f"PACK_ROPE_SPATIAL_SCALE {float(c['CANVAS_MULTIPLE']):.1f}" in pack_c,
      f"expects a {float(c['CANVAS_MULTIPLE']):.1f} literal in wubumm_h3_pack.c")

# ---- the shift formula, then the curve it produces ---------------------------------------
m = find(r"sigmas\[i\]\s*=\s*([^;]+);", sched, "sched sigma formula")
formula = m.group(1).strip()
check("sched shift formula", "shift * t / (1.f + (shift - 1.f) * t)" in formula, formula)


def sigma(base: float, shift: float) -> float:
    return shift * base / (1.0 + (shift - 1.0) * base)


def slope(sv: float) -> float:
    """d(sigma_audio)/d(sigma_video) at a given video sigma, inverting the shift=12 curve."""
    base = sv / (12.0 - 11.0 * sv)
    va, vb = sigma(base, 12.0), sigma(base - 1e-6, 12.0)
    aa, ab = sigma(base, 3.0), sigma(base - 1e-6, 3.0)
    return (aa - ab) / (va - vb)


worst = 0.0
rows = 0
for row in fx["sigma_schedule"]:
    if row["sigma_v"] >= 1.0:
        continue
    rows += 1
    worst = max(worst, abs(slope(row["sigma_v"]) - row["slope"]))
check("sigma slope curve", rows > 0 and worst < 0.02, f"{rows} rows, worst delta {worst:.6f}")

# ---- audio clock (the value is documentation in v2, not a macro) --------------------------
m = re.search(r"AUDIO_LATENT_FPS\s*=\s*([0-9]+)", v2)
if m:
    check("audio latent fps", float(m.group(1)) == float(c["AUDIO_LATENT_FPS"]),
          f"documented {m.group(1)}, fixture {c['AUDIO_LATENT_FPS']}")
else:
    print(f"INFO  audio latent fps       not defined in {V2.name}; fixture says "
          f"{c['AUDIO_LATENT_FPS']} (row count arrives at runtime as H3_AUDIO_ROWS)")

print(f"\nfixture: {FIX.relative_to(ROOT)}")
if failures:
    print(f"LAYOUT CHECKS: FAIL ({len(failures)}): {', '.join(failures)}")
    sys.exit(1)
print("LAYOUT CHECKS: PASS (source-parsed)")
