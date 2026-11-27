"""Build the training-pair cache: capture real latents via ComfyUI runs, decode
with the teacher, and store (latent, pixels) pairs.

Phase A (server up): run N generations with WubuLatentTap -> latents land in
    D:/WuBuMM_build/h3_latents/
Phase B (server down): teacher-decode each latent -> .pt pair files.

Usage:
    python build_pairs.py --latents D:/WuBuMM_build/h3_latents \
                          --out D:/WuBuMM_build/taeh3_pairs \
                          [--heldout D:/WuBuMM_build/taeh3_pairs_heldout]
"""
import argparse
import glob
import os
import sys

import torch

sys.path.insert(0, "D:/engines/ComfyUI")
sys.path.insert(0, "C:/Users/eman5/WuBuMM")
import wubu_taeh3  # noqa: E402
from wubu_taeh3.teacher import TeacherVAE  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--latents", default="D:/WuBuMM_build/h3_latents")
    ap.add_argument("--out", default="D:/WuBuMM_build/taeh3_pairs")
    ap.add_argument("--heldout", default="")
    ap.add_argument("--heldout-frac", type=float, default=0.2)
    args = ap.parse_args()

    files = sorted(glob.glob(f"{args.latents}/*.safetensors"))
    assert files, f"no latents in {args.latents}"
    os.makedirs(args.out, exist_ok=True)
    held_dir = None
    if args.heldout:
        os.makedirs(args.heldout, exist_ok=True)
        n_hold = max(1, int(len(files) * args.heldout_frac))
        hold_set = set(files[-n_hold:])  # newest clips as held-out
    else:
        hold_set = set()

    teacher = TeacherVAE()
    done = skipped = failed = 0
    for f in files:
        out_dir = args.heldout if f in hold_set else args.out
        base = os.path.splitext(os.path.basename(f))[0]
        out_path = os.path.join(out_dir, base + ".pt")
        if os.path.exists(out_path):
            skipped += 1
            continue
        try:
            from safetensors.torch import load_file
            sd = load_file(f)
            key = "samples" if "samples" in sd else next(iter(sd))
            lat = sd[key].float()
            if lat.dim() == 4:
                lat = lat.unsqueeze(0)              # [24,T,h,w] -> [1,24,T,h,w]
            if lat.shape[1] != 24:
                print(f"skip {base}: {lat.shape[1]}ch not video latent")
                continue
            pix = teacher.decode(lat)                    # [B,T,H,W,C] per teacher.py test
            if pix.dim() == 5 and pix.shape[-1] == 3:
                pix = pix.permute(0, 4, 1, 2, 3).contiguous()
            torch.save({"latent": lat[0], "pixels": pix[0]}, out_path)
            done += 1
            print(f"[{done}] {base}: latent {tuple(lat.shape)} -> pixels {tuple(pix.shape)}")
        except Exception as e:
            failed += 1
            print(f"FAIL {base}: {e}")
    print(f"\ndone: {done} new, {skipped} skipped, {failed} failed")
    print(f"train pairs:   {len(glob.glob(args.out + '/*.pt'))}")
    if args.heldout:
        print(f"heldout pairs: {len(glob.glob(args.heldout + '/*.pt'))}")


if __name__ == "__main__":
    main()
