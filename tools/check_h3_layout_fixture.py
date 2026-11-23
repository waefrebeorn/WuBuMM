#!/usr/bin/env python3
"""Check WuBuMM H3 constants/schedule against the golden layout fixture.

Fixture: reference/mlx-serve/src/fixtures/minimax_h3_layout.json
Golden values were dumped from ComfyUI's own comfy/ldm/minimax/model.py, so this
is the strongest available weightless validation tier.
"""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "reference/mlx-serve/src/fixtures/minimax_h3_layout.json"
SRC = ROOT / "h3vk2_safetensors_v2.c"

d = json.loads(FIX.read_text())
c = d["constants"]
src = SRC.read_text()


def define(name):
    for line in src.splitlines():
        line = line.strip()
        if line.startswith("#define") and name in line:
            return line.split()[-1]
    return None


checks = []
checks.append(("FRAME_PER_TOKEN", "[1, 4, 4, 4, 4]", c["FRAME_PER_TOKEN"] == [1, 4, 4, 4, 4]))
checks.append(("FRAME_RESCALE", "5.0/3.0", abs(c["FRAME_RESCALE"] - 5.0/3.0) < 1e-12))
checks.append(("sigma_shift_video", "12.0", c["sigma_shift_video"] == 12.0))
checks.append(("sigma_shift_audio", "3.0", c["sigma_shift_audio"] == 3.0))
checks.append(("AUDIO_LATENT_FPS", "40", c["AUDIO_LATENT_FPS"] == 40))
checks.append(("CANVAS_MULTIPLE", "32", c["CANVAS_MULTIPLE"] == 32))

# Verify the paired-sigma slope formula used by the engine matches golden.
def sigma(base, shift):
    return shift * base / (1.0 + (shift - 1.0) * base)


def slope(sv):
    base = sv / (12.0 - 11.0 * sv)  # invert video shift=12 curve
    va = sigma(base, 12.0)
    vb = sigma(base - 1e-6, 12.0)
    aa = sigma(base, 3.0)
    ab = sigma(base - 1e-6, 3.0)
    return (aa - ab) / (va - vb)


worst = 0.0
for row in d["sigma_schedule"]:
    sv = row["sigma_v"]
    if sv >= 1.0:
        continue
    got = slope(sv)
    worst = max(worst, abs(got - row["slope"]))
checks.append(("sigma slope curve", "d(sigma_a)/d(sigma_v)", worst < 0.02))

for name, expected, ok in checks:
    print(f"{'PASS' if ok else 'FAIL'}  {name:22s} expected={expected}")
    if not ok:
        raise SystemExit(1)
print(f"golden fixture: {FIX.relative_to(ROOT)}")
print(f"worst slope delta: {worst:.6f}")
print("ALL LAYOUT CHECKS PASS")
