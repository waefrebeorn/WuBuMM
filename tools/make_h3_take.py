#!/usr/bin/env python3
"""make_h3_take.py -- one command: prompt -> mp4, using the C11 Vulkan engine.

Chains the four pieces that each cost a run to get right:

  1. conditioning      tools/h3_te_server.py  (ComfyUI's text stack; our own encoder disagrees at
                                              cos 0.0009 with the reference)
  2. probe             one 1-step run so the engine emits build/c_cos_sin.bin
  3. spec rotary       tools/build_spec_rope.py rewrites the audio rows to the reference
                       `_audio_grid` positions -- MUST be rebuilt after every prompt change or the
                       audio rows rotate from a stale base and video parity silently drops
  4. sample + decode   2-step (or N-step) run, then tools/make_take.py (undoes the engine's
                       denormalisation, decodes with the full VAE wrapper, muxes at 24 fps)

    python tools/make_h3_take.py "a lone guitarist on a rooftop at sunset, ..." --steps 2 --out build/take

Knobs that matter: H3_SPEC_ROPE=1 and H3_AUDIO_ROWS=74 (= 2 * round(22/24*40) audio latents) are
required for parity; both are set here.
"""
import argparse
import os
import subprocess
import sys

REPO = "C:/Users/eman5/WuBuMM"
ENGINE = os.path.join(REPO, "build", "h3vk2_pi_tiled.exe")
CKPT = "C:/AI_NVMe/models/h3/minimax_h3_pi2step_f16.safetensors"
PY = "C:/AI_NVMe/pi3/venv/Scripts/python.exe"
AUDIO_ROWS = "74"
VIDEO_PATCHES = "784"


def run(cmd, env=None, label=""):
    print(f"\n== {label or cmd[0]}")
    e = {**os.environ, **(env or {})}
    r = subprocess.run(cmd, cwd=REPO, env=e, capture_output=True, text=True)
    tail = (r.stdout or "").strip().splitlines()[-3:] + (r.stderr or "").strip().splitlines()[-3:]
    for line in tail:
        print("   " + line[:150])
    if r.returncode != 0:
        print(f"   FAILED rc={r.returncode}")
        sys.exit(r.returncode)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt")
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--out", default="build/take")
    ap.add_argument("--skip-te", action="store_true", help="reuse build/text_embeds_raw.bin")
    ap.add_argument("--local-te", action="store_true",
                    help="use our own C11-side encoder instead of ComfyUI (verified cos 0.999988044)")
    args = ap.parse_args()

    if not args.skip_te:
        if args.local_te:
            # Our encoder, not ComfyUI's. Verified against the reference conditioning at
            # cos 0.999988044 (build/text_probe_causal.bin vs ref_cond_raw.pt), so the pipeline no
            # longer needs a ComfyUI server on :8189 to prompt.
            _te = "build/text_embeds_raw.bin"
            run([PY, "tools/h3_encode_text.py", args.prompt, _te], label="1/4 text conditioning (local)")
        else:
            run([PY, "tools/h3_te_server.py", args.prompt], label="1/4 text conditioning")

    probe = "build/out_probe_auto.bin"
    run([ENGINE, CKPT, "1", probe], env={"H3_AUDIO_ROWS": AUDIO_ROWS},
        label="2/4 1-step probe (writes c_cos_sin.bin)")

    run([PY, "tools/build_spec_rope.py"],
        env={"H3_AUDIO_ROWS": AUDIO_ROWS, "H3_VIDEO_PATCHES": VIDEO_PATCHES},
        label="3/4 spec rotary for the audio rows")

    out = "build/out_auto.bin"
    run([ENGINE, CKPT, str(args.steps), out],
        env={"H3_SPEC_ROPE": "1", "H3_AUDIO_ROWS": AUDIO_ROWS}, label=f"4/4 {args.steps}-step sample")

    run([PY, "tools/make_take.py", out, "--audio", "build/h3_dit_audio_latent.bin",
         "--fps", "24", "--out", args.out], label="decode + mux")
    print(f"\nwrote {args.out}.mp4")


if __name__ == "__main__":
    main()
