"""Parity harness: WuBu-TAEH3 vs official teacher VAE.

Reports PSNR / SSIM / LPIPS(vs-teacher) and decode speed on held-out latents.
Usage:
    python parity.py --pairs D:/WuBuMM_build/taeh3_pairs_heldout \
                     --ckpt E:/WuBuMM/weights/wubu_taeh3/wubu_taeh3_best.pth
"""
import argparse
import glob
import sys
import time

import torch

sys.path.insert(0, "D:/engines/ComfyUI")
sys.path.insert(0, "C:/Users/eman5/WuBuMM")
from arch import WubuTaeh3          # noqa: E402
from teacher import TeacherVAE      # noqa: E402


def psnr(a, b):
    mse = ((a - b) ** 2).mean().clamp_min(1e-10)
    return float(10 * torch.log10(1.0 / mse))


def ssim_simple(a, b):
    """Cheap global contrast/structure proxy (not windowed SSIM)."""
    mu_a, mu_b = a.mean(), b.mean()
    va, vb = a.var(unbiased=False), b.var(unbiased=False)
    cov = ((a - mu_a) * (b - mu_b)).mean()
    c1, c2 = 1e-4, 9e-4
    return float(((2*mu_a*mu_b + c1) * (2*cov + c2)) /
                 ((mu_a**2 + mu_b**2 + c1) * (va + vb + c2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="D:/WuBuMM_build/taeh3_pairs")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--max", type=int, default=8)
    args = ap.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    model = WubuTaeh3(widths=tuple(ckpt.get("widths", [192, 128, 96, 64])))
    model.load_state_dict(ckpt["model"])
    model.to("cuda").eval()

    files = sorted(glob.glob(f"{args.pairs}/*.pt"))[:args.max]
    assert files, f"no pairs in {args.pairs}"
    teacher = TeacherVAE()

    import lpips as lpips_mod
    lpips_fn = lpips_mod.LPIPS(net="vgg").to("cuda").eval()
    lp = []
    psnrs, ssims = [], []
    t_student = t_teacher = 0.0
    n_frames = 0
    with torch.no_grad():
        for f in files:
            d = torch.load(f, map_location="cpu", weights_only=True)
            lat, ref = d["latent"].unsqueeze(0), d["pixels"].unsqueeze(0)

            t0 = time.time()
            ours = model(lat.cuda()).clamp(0, 1)
            torch.cuda.synchronize()
            t_student += time.time() - t0

            # teacher re-decode from the SAME latent for apples-to-apples parity
            t0 = time.time()
            tgt = teacher.decode(lat)
            t_teacher += time.time() - t0
            tgt = tgt.permute(0, 4, 1, 2, 3) if tgt.shape[-1] == 3 else tgt

            tmin = min(ours.shape[2], tgt.shape[2])
            h = min(ours.shape[3], tgt.shape[3]); w = min(ours.shape[4], tgt.shape[4])
            ours, tgt = ours[:, :, :tmin, :h, :w], tgt[:, :, :tmin, :h, :w]
            psnrs.append(psnr(ours.cpu(), tgt.cpu()))
            ssims.append(ssim_simple(ours.cpu(), tgt.cpu()))
            tmin2 = min(ours.shape[2], 4)
            bidx = torch.linspace(0, ours.shape[2] - 1, tmin2).long()
            pf = ours[:, :, bidx].permute(0, 2, 1, 3, 4).flatten(0, 1)
            tf_ = tgt[:, :, bidx].permute(0, 2, 1, 3, 4).flatten(0, 1)
            lp.append(float(lpips_fn(pf.cuda() * 2 - 1,
                                     tf_.cuda() * 2 - 1).mean().item()))
            n_frames += tmin
            print(f"{f.split(chr(92))[-1]}: PSNR {psnrs[-1]:.2f}dB SSIM~{ssims[-1]:.4f}")

    print("\n==== PARITY SUMMARY ====")
    print(f"clips:        {len(psnrs)}  frames: {n_frames}")
    print(f"PSNR mean:    {sum(psnrs)/len(psnrs):.2f} dB  (target >=30)")
    print(f"SSIM~ mean:   {sum(ssims)/len(ssims):.4f}")
    if lp:
        print(f"LPIPS mean:   {sum(lp)/len(lp):.4f}  (target <=0.10)")
    fps_s = n_frames / max(t_student, 1e-6)
    fps_t = n_frames / max(t_teacher, 1e-6)
    print(f"student:      {t_student:.2f}s total ({fps_s:.1f} frames/s)")
    print(f"teacher:      {t_teacher:.2f}s total ({fps_t:.1f} frames/s)")
    print(f"speedup:      {t_teacher/t_student:.1f}x")


if __name__ == "__main__":
    main()
