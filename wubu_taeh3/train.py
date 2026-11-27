"""Distillation training for WuBu-TAEH3.

Loss: L1 + 0.1 * (deep feature LPIPS-lite via VGG if available, else gradient loss).
8GB-safe: student on GPU, teacher decode done OFFLINE into cached pairs (data.py),
so training never holds the 5GB ViT-VAE in memory.

Usage:
    python train.py --pairs D:/WuBuMM_build/taeh3_pairs --steps 4000
"""
import argparse
import os
import random
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))
from arch import WubuTaeh3            # noqa: E402
from data import Taeh3PairDataset     # noqa: E402


def gradient_loss(pred, target):
    """Edge-aware term: matches image gradients (cheap LPIPS substitute)."""
    gx_p = pred[:, :, :, :, 1:] - pred[:, :, :, :, :-1]
    gx_t = target[:, :, :, :, 1:] - target[:, :, :, :, :-1]
    gy_p = pred[:, :, :, 1:, :] - pred[:, :, :, :-1, :]
    gy_t = target[:, :, :, 1:, :] - target[:, :, :, :-1, :]
    return F.l1_loss(gx_p, gx_t) + F.l1_loss(gy_p, gy_t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="D:/WuBuMM_build/taeh3_pairs")
    ap.add_argument("--out", default="E:/WuBuMM/weights/wubu_taeh3")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--window", type=int, default=5)
    ap.add_argument("--lpips", action="store_true",
                    help="add LPIPS perceptual loss (VGG)")
    ap.add_argument("--lpips-wt", type=float, default=0.15,
                    help="LPIPS loss weight (default 0.15)")
    ap.add_argument("--resume", default=None,
                    help="path to checkpoint to resume from (loads model/step)")
    ap.add_argument("--psnr-aux", action="store_true",
                    help="add MSE-based PSNR auxiliary (encourages higher PSNR)")
    ap.add_argument("--grad-ckpt", action="store_true",
                    help="gradient checkpointing (trades ~20% speed for ~50% memory)")
    ap.add_argument("--train-res", type=int, default=1,
                    help="resolution divider: 1=full, 2=half (176x304), 4=quarter (88x152)")
    args = ap.parse_args()

    dev = "cuda"
    model = WubuTaeh3().to(dev).train()
    # Gradient checkpointing: trades ~20% speed for ~50% activation memory.
    # Critical for 8GB GPUs where activations (not params) are the bottleneck.
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        print("gradient checkpointing: ENABLED")
    elif hasattr(model, "set_gradient_checkpointing"):
        model.set_gradient_checkpointing(True)
        print("gradient checkpointing: ENABLED")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"student params: {n_params/1e6:.2f}M")

    t_start = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=dev)
        model.load_state_dict(ckpt["model"])
        t_start = ckpt.get("step", 0)
        print(f"resumed from {args.resume} at step {t_start}")
        if t_start >= args.steps:
            print("resume step >= target steps — nothing to do")
            return

    ds = Taeh3PairDataset(args.pairs, window=args.window)
    print(f"pairs dir: {len(ds.files)} files, epoch={len(ds)}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.05)
    t_iter = iter(ds)
    t_start_time = time.time()

    # Resolution scaling: train at lower res to fit 8GB GPU.
    # Teacher pairs are at 352x608; downsample to train_res for training.
    # Student learns low-res decode; full-res done at inference via upscale.
    train_res = args.train_res  # 0 = full res, 2 = half, 4 = quarter
    if train_res > 1:
        print(f"training at 1/{train_res} resolution (memory saving {train_res**2}x)")

    lpips_fn = None
    if args.lpips:
        import lpips as lpips_mod
        lpips_fn = lpips_mod.LPIPS(net="vgg").to(dev).eval()
        for p in lpips_fn.parameters():
            p.requires_grad_(False)
        lpips_mem = sum(p.nelement() * p.element_size() for p in lpips_fn.parameters()) / 1e6
        print(f"LPIPS(VGG) loss enabled (wt={args.lpips_wt}, {lpips_mem:.0f}MB on GPU)")

    best = float("inf")
    t0 = time.time() + t_start_time
    for step in range(1, args.steps + 1):
        idxs = [random.randrange(len(ds)) for _ in range(args.bs)]
        batch = [ds[i] for i in idxs]
        def b5(t):  # ensure batched [B,C,T,...]
            return t.unsqueeze(0) if t.dim() in (3, 4) else t
        lat = torch.cat([b5(x["latent"]) for x in batch]).to(dev)
        tgt = torch.cat([b5(x["pixels"]) for x in batch]).to(dev)

        # Resolution scaling: downsample target to save memory
        if train_res > 1:
            tgt = F.interpolate(tgt.float(), scale_factor=1.0/train_res,
                                mode="bilinear", align_corners=False)

        pred = model(lat, use_checkpoint=args.grad_ckpt)

        # Match prediction resolution to target
        if train_res > 1:
            pred = F.interpolate(pred.float(), scale_factor=1.0/train_res,
                                 mode="bilinear", align_corners=False)
        # align lengths (teacher trim rules may vary by chunking)
        t_min = min(pred.shape[2], tgt.shape[2])
        pred, tgt = pred[:, :, :t_min], tgt[:, :, :t_min]

        l1 = F.l1_loss(pred, tgt)
        gl = gradient_loss(pred, tgt)
        loss = l1 + 0.1 * gl
        pl = None
        if lpips_fn is not None:
            # pred/tgt [B,C,T,H,W] -> LPIPS wants [B,C,H,W]; sample up to 4 frames
            bidx = torch.linspace(0, pred.shape[2] - 1,
                                  min(4, pred.shape[2])).long()
            pf = pred[:, :, bidx].permute(0, 2, 1, 3, 4).flatten(0, 1)
            tf = tgt[:, :, bidx].permute(0, 2, 1, 3, 4).flatten(0, 1)
            pl = lpips_fn(pf * 2 - 1, tf * 2 - 1).mean()
            loss = loss + args.lpips_wt * pl
        # PSNR auxiliary: maximize PSNR ≈ minimize MSE → add small MSE term
        if args.psnr_aux:
            mse = F.mse_loss(pred, tgt)
            psnr_aux = 10 * torch.log10(1.0 / (mse + 1e-12))
            loss = loss + 0.001 * mse  # tiny weight — just enough signal

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % 50 == 0 or step == 1:
            elapsed = time.time() - t0_time
            sps = step / elapsed if elapsed > 0 else 0
            msg = f"[{step}/{args.steps}] l1={l1.item():.4f} grad={gl.item():.4f}"
            if pl is not None:
                msg += f" lpips={pl.item():.4f}"
            print(msg + f" ({sps:.2f} it/s)", flush=True)
        if step % 500 == 0 or step == args.steps:
            os.makedirs(args.out, exist_ok=True)
            vloss = l1.item()
            ckpt = {"model": model.state_dict(), "step": step,
                    "widths": [192, 128, 96, 64], "val_l1": vloss}
            torch.save(ckpt, f"{args.out}/wubu_taeh3_last.pth")
            if vloss < best:
                best = vloss
                torch.save(ckpt, f"{args.out}/wubu_taeh3_best.pth")
                print(f"  new best {best:.4f}")
    print(f"done. best l1 {best:.4f}")


if __name__ == "__main__":
    random.seed(0)
    torch.manual_seed(0)
    main()
