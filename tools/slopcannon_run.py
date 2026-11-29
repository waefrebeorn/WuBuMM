#!/usr/bin/env python3
"""slopcannon_run.py — fire a scene table against the local H3 engine, take by take.

A take is one H3 clip: 5.1667 s of generated picture and audio from a reference still
that is BOTH frame 0 and the identity reference. Nothing here writes the master; this
stage only produces takes and the JSON ledger of what was fired and what came back.

Usage:
  python tools/slopcannon_run.py --plan build/obama/SCENES_LOCAL.json --refs build/obama/refs \
      --takes build/obama/takes --only S01
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import slopcannon_local as S  # noqa: E402


def vehicle(plan, sc):
    """Event first, then the look, then the locks. The event sentence leads because a
    vehicle that opens on atmosphere gets an atmosphere back."""
    lines = [sc["event"], ""]
    lines.append(f"MOTION, second by second: {sc['motion']}")
    lines.append(f"LOOK: {sc['look']}")
    lines.append(f"CAST LOCK: {plan['cast_lock']}")
    lines.append(f"WORLD: {plan['world']}")
    if sc.get("sing"):
        lines.append(
            "PERFORMANCE: he sings the lyric straight into the camera. Mouth open on the "
            "sung vowels, jaw and throat visibly working, small natural head movement, eyes "
            "on the lens. No lip-sync to any external track is attempted; his mouth simply "
            "moves like a man singing these words."
        )
    else:
        lines.append("PERFORMANCE: nobody sings and nobody speaks in this shot. Mouths stay shut.")
    lines.append(
        "HARD RULE: no on-screen text, no captions, no logos, no watermarks, no extra "
        "people, no cartoon or anime style. Photographic, single continuous take, "
        "one camera, one lens, natural motion blur."
    )
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--refs", required=True)
    ap.add_argument("--takes", required=True)
    ap.add_argument("--only", default="")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--w", type=int, default=None)
    ap.add_argument("--h", type=int, default=None)
    ap.add_argument("--len", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    plan = json.load(open(a.plan, encoding="utf-8"))
    eng = plan["engine"]
    w = a.w or eng["width"]
    h = a.h or eng["height"]
    ln = a.len or eng["length"]
    steps = a.steps or eng["steps"]
    os.makedirs(a.takes, exist_ok=True)
    os.makedirs(os.path.join(a.takes, "vehicles"), exist_ok=True)
    ledger_path = os.path.join(a.takes, "LEDGER.json")
    ledger = json.load(open(ledger_path, encoding="utf-8")) if os.path.exists(ledger_path) else {}

    wanted = {x.strip() for x in a.only.split(",") if x.strip()}
    for sc in plan["scenes"]:
        if wanted and sc["id"] not in wanted:
            continue
        out = os.path.join(a.takes, f"{sc['id']}.mp4")
        if os.path.exists(out) and os.path.getsize(out) > 100000 and not wanted:
            print(f"skip {sc['id']} (have {os.path.getsize(out)} B)")
            continue
        vpath = os.path.join(a.takes, "vehicles", f"{sc['id']}.txt")
        text = vehicle(plan, sc)
        open(vpath, "w", encoding="utf-8").write(text + "\n")
        ref = os.path.join(a.refs, sc["ref"] + ".png")
        print(f"== {sc['id']}  {sc['t_in']}-{sc['t_out']}s  ref={sc['ref']}  {w}x{h} len={ln}")
        t0 = time.time()
        try:
            S.fire(ref, text, out, w, h, ln, a.seed, steps)
            entry = {"id": sc["id"], "ref": sc["ref"], "t_in": sc["t_in"], "t_out": sc["t_out"],
                     "w": w, "h": h, "len": ln, "steps": steps, "seed": a.seed,
                     "wall_s": round(time.time() - t0, 1), "out": out, "vehicle": vpath,
                     "status": "ok"}
        except SystemExit as e:
            entry = {"id": sc["id"], "ref": sc["ref"], "status": f"fail:{e}", "wall_s": round(time.time() - t0, 1)}
            print("FAILED", sc["id"], e)
        ledger[sc["id"]] = entry
        json.dump(ledger, open(ledger_path, "w", encoding="utf-8"), indent=2)
    print("ledger:", ledger_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
