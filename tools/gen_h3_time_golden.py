#!/usr/bin/env python3
"""Generate torch-exact goldens for the H3 time contracts (schedule + AdaLN curve + Euler step).

The C implementations in src/wubumm_h3_time.c claim to reproduce reference/ComfyUI-RH-MiniMax-H3
(sampler_core.shifted_sigma_schedule / euler_eta0_step, adaln_curve.interpolate_curve_table).
Claiming is not checking: this script runs the *torch* expressions and writes their float32 results to
a text golden, which tools/test_h3_time.c then has to match.

usage: python3 tools/gen_h3_time_golden.py [--out build/_h3_time_golden.txt]
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CKPT = Path("D:/models/h3/minimax_h3_pi4step_f16.safetensors")


def shifted_sigmas(torch, points: int, shift: float) -> list[float]:
    base = torch.linspace(1.0, 0.0, points, device="cpu", dtype=torch.float32)
    shifted = shift * base / (1.0 + (shift - 1.0) * base)
    shifted = torch.unique_consecutive(shifted)
    if points > 1 and float(shifted[-1]) > 0.0:
        shifted = torch.cat((shifted, torch.zeros(1, dtype=torch.float32)))
    return [float(v) for v in shifted.tolist()]


def load_table() -> np.ndarray:
    with open(CKPT, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        e = hdr["adaln_t_table"]
        f.seek(8 + n + e["data_offsets"][0])
        raw = f.read(e["data_offsets"][1] - e["data_offsets"][0])
    return np.frombuffer(raw, dtype=np.float32).reshape(e["shape"]).copy()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "build" / "_h3_time_golden.txt"))
    a = ap.parse_args()
    try:
        import torch
    except Exception as exc:  # pragma: no cover
        print(f"SKIP no torch ({exc})")
        return 0
    if not CKPT.exists():
        print(f"SKIP no checkpoint at {CKPT}")
        return 0

    lines: list[str] = []
    for points, shift in ((2, 12.0), (4, 12.0), (4, 3.0), (8, 12.0), (50, 12.0), (50, 3.0)):
        sig = shifted_sigmas(torch, points, shift)
        lines.append("SIGMAS %d %.9g %d %s" % (points, shift, len(sig),
                                               " ".join("%.9g" % v for v in sig)))

    table = load_table()
    tt = torch.from_numpy(table).reshape(table.shape[0], table.shape[1])
    grid, k = table.shape
    for t in (0.0, 0.25, 0.5, 0.733, 0.999, 1.0):
        pos = min(max(t, 0.0), 1.0) * (grid - 1)
        lower = int(min(np.floor(pos), grid - 2))
        w = pos - lower
        out = torch.lerp(tt[lower], tt[lower + 1], float(w)).numpy().astype(np.float32)
        lines.append("TEMBED %.9g %d %s" % (t, k, " ".join("%.9g" % v for v in out)))

    # Euler: state, denoised, sigma pair. torch expression from sampler_core.euler_eta0_step.
    rng = np.random.default_rng(5)
    state = rng.standard_normal(16).astype(np.float32)
    denoised = rng.standard_normal(16).astype(np.float32)
    for sc, sn in ((1.0, 0.6988), (0.14, 0.05), (0.05, 0.0)):
        ratio = np.float32(sn) / np.float32(sc) if sc != 0 else np.float32(0.0)
        out = (ratio * state + (np.float32(1.0) - ratio) * denoised).astype(np.float32)
        lines.append("EULER %.9g %.9g %d %s %s %s" % (
            sc, sn, state.size,
            " ".join("%.9g" % v for v in state),
            " ".join("%.9g" % v for v in denoised),
            " ".join("%.9g" % v for v in out)))

    # The C test needs the same table the goldens came from; keep them side by side.
    tbl_path = Path(a.out).with_name("_adaln_t_table.f32")
    table.astype(np.float32).tofile(tbl_path)
    print(f"wrote {tbl_path} ({table.shape[0]}x{table.shape[1]})")

    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out_path} ({len(lines)} cases)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
