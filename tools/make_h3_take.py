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


def geometry(t, h, w):
    """Latent grid -> (pixel frames, audio rows, video patches). Raises on a non-lattice T.

    The video latent count sits on comfy's temporal lattice (`video_latent_t =
    ((frame_count-5)//17)*5+2`), so only 5k+2 latents exist. Everything downstream is derived
    here instead of hardcoded: audio rows are NOT 6*LATENT_T, they are 2*round(frames/24*40).
    """
    if t < 2 or (t - 2) % 5:
        raise SystemExit(f"LATENT_T={t} is not on the 5k+2 lattice (2,7,12,17,22,27,32,37,...)")
    if h % 2 or w % 2:
        raise SystemExit(f"latent {h}x{w}: both sides must be even (video patches are 2x2)")
    frames = 17 * ((t - 2) // 5) + 5
    audio_rows = 2 * round(frames / 24 * 40)
    patches = t * (h // 2) * (w // 2)
    return frames, audio_rows, patches


def run(cmd, env=None, label="", log=None):
    """Run a stage. With `log`, stream output live to stdout AND the log file.

    Streaming matters: with capture_output the whole take is silent for minutes and a stuck
    phase cannot be told apart from slow work. And H3_NO_DEBUG belongs here, not in a hand-typed
    command: the engine's debug path downloads every buffer and is ~80x slower (docs/STATUS.md).
    """
    print(f"\n== {label or cmd[0]}", flush=True)
    e = {**os.environ, **(env or {})}
    e.setdefault("H3_NO_DEBUG", "1")
    if log:
        fh = open(log, "a", encoding="utf-8")
        fh.write(f"\n== {label}\n")
        p = subprocess.Popen(cmd, cwd=REPO, env=e, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, bufsize=1)
        tail = []
        for line in p.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            fh.write(line)
            fh.flush()
            tail = (tail + [line.rstrip()])[-6:]
        p.wait()
        fh.write(f"== rc={p.returncode}\n")
        fh.close()
        if p.returncode != 0:
            print(f"   FAILED rc={p.returncode}")
            sys.exit(p.returncode)
        return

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
                    help="(default behaviour, kept for old callers) use our own encoder")
    ap.add_argument("--comfy-te", action="store_true",
                    help="opt-in A/B: use the ComfyUI text stack on :8189 (cos 0.0009 vs reference)")
    ap.add_argument("--engine", default=ENGINE)
    ap.add_argument("--ckpt", default=CKPT)
    ap.add_argument("--t", type=int, default=7, help="latent frames (must be 5k+2)")
    ap.add_argument("--h", type=int, default=16, help="latent height (pixels = h*16)")
    ap.add_argument("--w", type=int, default=28, help="latent width  (pixels = w*16)")
    ap.add_argument("--seed", type=int, default=None, help="H3_SEED; omit for the engine default")
    ap.add_argument("--decode-device", default="cuda", choices=["cpu", "cuda"],
                    help="cuda = the reference's own fp16 VAE path; cpu = fp32, ~20x slower")
    ap.add_argument("--log", default=None, help="stream every stage to this file as well")
    ap.add_argument("--anchor", default=None,
                    help="first-frame anchor .bin from tools/h3_first_frame.py (fl2va conditioning)")
    ap.add_argument("--keep-latent", action="store_true",
                    help="copy the sampled latent next to the take (<out>_latent.bin). A take whose "
                         "latent is gone cannot be re-decoded when a decode setting looks wrong.")
    ap.add_argument("--no-tiling", action="store_true", help="decode the VAE untiled")
    args = ap.parse_args()

    frames, audio_rows, patches = geometry(args.t, args.h, args.w)
    print(f"GEOMETRY {args.t}x{args.h}x{args.w} -> {args.w * 16}x{args.h * 16} px, "
          f"{frames} frames, {audio_rows} audio rows, {patches} video patches")

    env = {"H3_AUDIO_ROWS": str(audio_rows)}
    if args.seed is not None:
        env["H3_SEED"] = str(args.seed)
    if args.anchor:
        env["H3_ANCHOR"] = args.anchor

    lg = args.log

    if not args.skip_te:
        if args.comfy_te:
            # Opt-in only. The ComfyUI text stack produced conditioning that disagreed with the
            # reference at cos 0.0009; the local encoder is at cos 0.999988044. Keep this path
            # for A/B work, never as the default.
            run([PY, "tools/h3_te_server.py", args.prompt], label="1/4 text conditioning (ComfyUI)", log=lg)
        else:
            run([PY, "tools/h3_encode_text.py", args.prompt, "build/text_embeds_raw.bin"],
                label="1/4 text conditioning (local, cos 0.999988044 vs reference)", log=lg)

    probe = "build/out_probe_auto.bin"
    run([args.engine, args.ckpt, "1", probe], env=env, log=lg,
        label="2/4 1-step probe (writes c_cos_sin.bin; the rope table depends on text_len)")

    run([PY, "tools/build_spec_rope.py"],
        env={**env, "H3_VIDEO_PATCHES": str(patches)}, log=lg,
        label="3/4 spec rotary for the audio rows")

    out = "build/out_auto.bin"
    run([args.engine, args.ckpt, str(args.steps), out],
        env={**env, "H3_SPEC_ROPE": "1"}, label=f"4/4 {args.steps}-step sample", log=lg)
    if args.keep_latent:
        import shutil
        shutil.copyfile(out, args.out + "_latent.bin")

    dec = [PY, "tools/make_take.py", out, "--audio", "build/h3_dit_audio_latent.bin",
           "--fps", "24", "--out", args.out, "--h", str(args.h), "--w", str(args.w),
           "--device", args.decode_device]
    if args.no_tiling:
        dec.append("--no-tiling")
    run(dec, label="decode + mux", log=lg)
    print(f"\nwrote {args.out}.mp4")


if __name__ == "__main__":
    main()
