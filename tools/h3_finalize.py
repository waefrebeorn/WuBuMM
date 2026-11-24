#!/usr/bin/env python3
"""H3 finalize: native DiT latent -> video (C11 VAE) + audio (BigVGAN) -> MP4.

Steps
  1. denormalize the DiT latent with the CHECKPOINT's latents_mean/std
     (read from the video-VAE safetensors metadata — never hardcoded)
  2. run the C11 ViT decoder (build/h3_vae_st.exe) for all 36 blocks
  3. unpack with the real _unpack_tensors_3d layout + ImageNet denorm -> mp4
  4. decode the audio latent with the release BigVGAN audio VAE -> wav
  5. mux

Usage:
  h3_finalize.py --latent build/dit_20step_convrot.bin \
                 --video-vae C:/AI_NVMe/pi3/models/vae/minimax_h3_video_vae_int8_convrot.safetensors \
                 --audio-vae C:/AI_NVMe/pi3/models/vae/minimax_h3_audio_vae_fp32.safetensors \
                 --out build/h3_native [--audio-latent build/h3_dit_audio_latent.bin]
"""
import argparse
import json
import os
import struct
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
PY = os.path.join(REPO, ".venv_wubumm", "Scripts", "python.exe")


def vae_stats(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    meta = hdr["__metadata__"]["minimax_h3_video_vae"]
    m = json.loads(meta)
    return (np.array(m["latents_mean"], dtype=np.float32),
            np.array(m["latents_std"], dtype=np.float32))


def read_bin(path):
    with open(path, "rb") as f:
        rows, cols = struct.unpack("ii", f.read(8))
        data = np.frombuffer(f.read(), dtype=np.float32)
    return data.reshape(rows, cols)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--latent", required=True)
    ap.add_argument("--video-vae", required=True)
    ap.add_argument("--audio-vae", default=None)
    ap.add_argument("--audio-latent", default="build/h3_dit_audio_latent.bin")
    ap.add_argument("--out", default="build/h3_native")
    ap.add_argument("--grid", default="7,16,28")
    ap.add_argument("--blocks", type=int, default=36)
    ap.add_argument("--skip-decode", action="store_true")
    args = ap.parse_args()

    lat = read_bin(args.latent)
    print("DiT latent %s range [%.4f, %.4f]" % (lat.shape, lat.min(), lat.max()))
    mean, std = vae_stats(args.video_vae)
    assert mean.size == lat.shape[1], (mean.size, lat.shape)
    denorm = lat * std[None, :] + mean[None, :]
    zpath = args.out + "_vae_input.bin"
    with open(zpath, "wb") as f:
        f.write(struct.pack("ii", lat.shape[0], lat.shape[1]))
        f.write(denorm.astype(np.float32).tobytes())
    print("denormalized latent (checkpoint mean/std) -> %s range [%.4f, %.4f]" % (
        zpath, denorm.min(), denorm.max()))

    dec = args.out + "_decoded.bin"
    if not args.skip_decode:
        cmd = [os.path.join(REPO, "build", "h3_vae_st.exe"), args.video_vae, zpath, dec, str(args.blocks)]
        print("running", " ".join(cmd))
        r = subprocess.run(cmd, cwd=REPO)
        if r.returncode != 0:
            print("VAE decode FAILED rc=%d" % r.returncode)
            return 1

    r = subprocess.run([PY, os.path.join(HERE, "unpack_vae_out.py"), dec, args.out, args.grid], cwd=REPO)
    if r.returncode != 0:
        return 1

    wav = args.out + "_audio.wav"
    have_audio = False
    if args.audio_vae and os.path.exists(args.audio_latent):
        r = subprocess.run([PY, os.path.join(HERE, "audio_vae_decode.py"),
                            args.audio_vae, args.audio_latent, wav], cwd=REPO)
        have_audio = (r.returncode == 0 and os.path.exists(wav))

    mp4 = args.out + ".mp4"
    if have_audio:
        final = args.out + "_av.mp4"
        r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", mp4, "-i", wav,
                            "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", final],
                           cwd=REPO)
        print("final A/V: %s (rc=%d)" % (final, r.returncode))
    else:
        print("video only: %s" % mp4)
    return 0


if __name__ == "__main__":
    sys.exit(main())
