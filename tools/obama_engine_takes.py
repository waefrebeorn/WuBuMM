#!/usr/bin/env python3
"""obama_engine_takes.py — fire the Obama MV scene table through the C11 engine, take by take.

This is the local replacement for the ComfyUI take loop in `tools/slopcannon_local.py`. The
difference that matters: every frame comes from `build/h3vk2_pi_tiled*.exe`, our own DiT, with
our own text encoder and our own sampler. No server on :8189.

One take = one DiT run at the geometry you ask for. The song stays the master; the take's own
audio is generated (H3 makes picture and sound together) and is dropped at assembly.

    python tools/obama_engine_takes.py --plan build/obama/SCENES_LOCAL.json \
        --takes build/obama/takes_eng --t 37 --h 28 --w 16 \
        --engine build/h3vk2_pi_tiled_p37.exe --only S01

Geometry: T must be on the 5k+2 lattice. T=37 -> 124 frames = 5.1667 s at 24 fps, which is the
slot length of every scene in the table. Latent 28x16 -> 256x448 portrait.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from slopcannon_run import vehicle  # noqa: E402  (same vehicle grammar as the cloud loop)

PY = "C:/AI_NVMe/pi3/venv/Scripts/python.exe"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def frames_for(t):
    if t < 2 or (t - 2) % 5:
        raise SystemExit(f"LATENT_T={t} is not on the 5k+2 lattice")
    return 17 * ((t - 2) // 5) + 5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--takes", required=True)
    ap.add_argument("--t", type=int, default=37)
    ap.add_argument("--h", type=int, default=28)
    ap.add_argument("--w", type=int, default=16)
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--engine", default="build/h3vk2_pi_tiled_p37.exe")
    ap.add_argument("--only", default="")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force", action="store_true", help="re-fire takes that already exist")
    ap.add_argument("--anchor-dir", default=None,
                    help="pin each take's frame 0 to the scene's reference still (fl2va). "
                         "Anchors are built from build/obama/refs/<scenes[].ref>.png when missing.")
    ap.add_argument("--anchor-device", default="cpu", choices=["cpu", "cuda"],
                    help="device for the one-off VAE encode of each still (cpu dodges the GPU "
                         "while a take is sampling)")
    ap.add_argument("--anchor-zoom", type=float, default=1.0)
    ap.add_argument("--prompt-dir", default=None,
                    help="read each scene's prompt from <dir>/<SID>.txt instead of composing the "
                         "vehicle prose. Use with build/obama/prompts_struct for H3's native "
                         "integrated_multimodal_description envelope.")
    ap.add_argument("--cast-lock", default=None,
                    help="override plan['cast_lock']. With fl2va the anchor decides who is in "
                         "frame 0, so the text must describe THAT person or the take morphs away "
                         "from its own first frame by shot 30 (measured 2026-11-29).")
    ap.add_argument("--world", default=None, help="override plan['world']")
    ap.add_argument("--variants", default=None,
                    help="JSON {scene_id: {field: new_text}} applied in memory. Used to break a "
                         "degenerate sample: a highly symmetric description ('a perfect ring') can "
                         "collapse into a radial pattern, and asymmetry in the words fixes it "
                         "without touching the sampler.")
    a = ap.parse_args()

    plan = json.load(open(a.plan, encoding="utf-8"))
    if a.variants:
        var = json.load(open(a.variants, encoding="utf-8"))
        for sc in plan["scenes"]:
            if sc["id"] in var:
                sc.update(var[sc["id"]])
                print(f"variant applied to {sc['id']}: {', '.join(var[sc['id']].keys())}")
    if a.cast_lock:
        plan["cast_lock"] = a.cast_lock
    if a.world:
        plan["world"] = a.world
    os.makedirs(a.takes, exist_ok=True)
    os.makedirs(os.path.join(a.takes, "vehicles"), exist_ok=True)
    ledger_path = os.path.join(a.takes, "LEDGER.json")
    ledger = json.load(open(ledger_path, encoding="utf-8")) if os.path.exists(ledger_path) else {}

    wanted = {x.strip() for x in a.only.split(",") if x.strip()}
    frames = frames_for(a.t)
    n = 0
    for sc in plan["scenes"]:
        sid = sc["id"]
        if wanted and sid not in wanted:
            continue
        out = os.path.join(a.takes, sid)
        if os.path.exists(out + ".mp4") and os.path.getsize(out + ".mp4") > 50000 and not a.force:
            print(f"skip {sid} (have {os.path.getsize(out + '.mp4')} B)")
            continue
        text = vehicle(plan, sc)
        vfile = os.path.join(a.takes, "vehicles", sid + ".txt")
        with open(vfile, "w", encoding="utf-8") as f:
            f.write(text)

        # fl2va: the first frame must be the scene's own reference still, or the take is a
        # stranger holding the right pose. Build the anchor once per scene, reuse it.
        anchor = None
        if a.anchor_dir:
            ref = sc.get("ref")
            if not ref:
                print(f"   {sid}: no ref in the plan, skipping the anchor")
            else:
                os.makedirs(a.anchor_dir, exist_ok=True)
                anchor = os.path.join(a.anchor_dir, sid + ".bin")
                ref_png = os.path.join(REPO, "build", "obama", "refs", ref + ".png")
                if not os.path.exists(anchor):
                    cmd = [PY, os.path.join(HERE, "h3_first_frame.py"), "--ref", ref_png,
                           "--out", anchor, "--h", str(a.h), "--w", str(a.w),
                           "--device", a.anchor_device, "--zoom", str(a.anchor_zoom)]
                    r = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
                    if r.returncode != 0 or not os.path.exists(anchor):
                        print(f"   ANCHOR FAILED {ref}: {r.stderr.strip()[-300:]}")
                        anchor = None
                    else:
                        print("   anchor: " + (r.stdout.strip().splitlines()[-2]
                                               if len(r.stdout.strip().splitlines()) > 1 else ""))
        ledger_tmp = {"anchor": anchor}

        t0 = time.time()
        cmd = [PY, os.path.join(HERE, "make_h3_take.py"), text,
               "--local-te", "--engine", a.engine,
               "--t", str(a.t), "--h", str(a.h), "--w", str(a.w),
               "--steps", str(a.steps), "--seed", str(a.seed + n), "--out", out,
               "--keep-latent",
               "--log", os.path.join(a.takes, sid + ".log")]
        if anchor:
            cmd += ["--anchor", anchor]
        print(f"\n### {sid} -> {out}.mp4  ({frames} frames, {a.w*16}x{a.h*16})")
        r = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
        dt = time.time() - t0
        ok = os.path.exists(out + ".mp4") and os.path.getsize(out + ".mp4") > 50000
        ledger[sid] = {
            "status": "ok" if ok else "FAILED",
            "rc": r.returncode,
            "seconds": round(dt, 1),
            "geometry": {"T": a.t, "H": a.h, "W": a.w, "frames": frames,
                         "px": f"{a.w*16}x{a.h*16}", "steps": a.steps, "seed": a.seed + n},
            "engine": a.engine,
            "vehicle": vfile,
            "anchor": anchor,
            "mp4": out + ".mp4" if ok else None,
            "sha256": sha256(out + ".mp4") if ok else None,
            "tail": (r.stdout or "").strip().splitlines()[-6:],
        }
        with open(ledger_path, "w", encoding="utf-8") as f:
            json.dump(ledger, f, indent=1)
        if not ok:
            print("   FAILED — see ledger")
            print("   " + "\n   ".join((r.stdout or "").strip().splitlines()[-6:]))
        else:
            print(f"   ok  {dt:.0f}s  {ledger[sid]['sha256'][:16]}")
        n += 1

    done = [k for k, v in ledger.items() if v.get("status") == "ok"]
    print(f"\nledger: {len(done)} ok / {len(ledger)} fired -> {ledger_path}")


if __name__ == "__main__":
    main()
