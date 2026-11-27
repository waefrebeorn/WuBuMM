"""WuBu-TAEH3 v3 training — fully optimized.

Based on Turbo-VAED (AAAI 2026) + our own research:
- Mixed precision (fp16) for 2x memory + speed
- Gradient accumulation (effective bs=32)
- Gradient checkpointing (stage-level)
- Cosine annealing with warmup
- Multi-scale distillation loss
- Proper loss weights: L1 + 1.0*LPIPS + 1.0*L_distill + 1e-7*L_KL
- pin_memory + non-blocking transfers
- Random temporal window augmentation
- Checkpoint resumption with full state
"""
import argparse
import os
import random
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import autocast, GradScaler
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(__file__))
from arch import WubuTaeh3
from data_v2 import Taeh3PairDataset


def gradient_loss(pred, target):
    gx_p = pred[:, :, :, :, 1:] - pred[:, :, :, :, :-1]
    gx_t = target[:, :, :, :, 1:] - target[:, :, :, :, :-1]
    gy_p = pred[:, :, :, 1:, :] - pred[:, :, :, :-1, :]
    gy_t = target[:, :, :, 1:, :] - target[:, :, :, :-1, :]
    return F.l1_loss(gx_p, gx_t) + F.l1_loss(gy_p, gy_t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="D:/WuBuMM_build/taeh3_pairs")
    ap.add_argument("--out", default="E:/WuBuMM/weights/wubu_taeh3")
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--bs", type=int, default=1)
    ap.add_argument("--accum", type=int, default=32,
                    help="gradient accumulation for effective batch size")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--window", type=int, default=8)
    ap.add_argument("--resolution", type=int, default=-1,
                    help="training resolution: -1=full, 256=quarter res (Turbo-VAED)")
    ap.add_argument("--grad-ckpt", action="store_true", default=True)
    ap.add_argument("--latent-down", type=int, default=1,
                    help="latent downsampling factor (2=half res, 4=quarter)")
    ap.add_argument("--fp16", action="store_true", default=True,
                    help="mixed precision training")
    ap.add_argument("--lpips-wt", type=float, default=1.0)
    ap.add_argument("--distill-wt", type=float, default=1.0)
    ap.add_argument("--kl-wt", type=float, default=1e-7)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--warmup", type=int, default=500,
                    help="warmup steps for LR scheduler")
    args = ap.parse_args()

    dev = "cuda"
    model = WubuTaeh3().to(dev).train()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"student params: {n_params/1e6:.2f}M")

    t_start = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=dev)
        model.load_state_dict(ckpt["model"])
        t_start = ckpt.get("step", 0)
        print(f"resumed from {args.resume} at step {t_start}")

    ds = Taeh3PairDataset(args.pairs, window=args.window,
                          resolution=args.resolution)
    print(f"pairs: {len(ds.files)} files, epoch={len(ds)}, "
          f"window={args.window}, res={args.resolution}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=1e-4, betas=(0.9, 0.95))

    # Cosine annealing with warmup
    def lr_lambda(step):
        if step < args.warmup:
            return step / max(1, args.warmup)
        progress = (step - args.warmup) / max(1, args.steps - args.warmup)
        return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * progress))

    import math
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    # Resume optimizer/scheduler state (optional)
    if args.resume and "opt" in ckpt:
        try:
            opt.load_state_dict(ckpt["opt"])
            if "sched" in ckpt:
                sched.load_state_dict(ckpt["sched"])
            print("resumed optimizer+scheduler state")
        except Exception as e:
            print(f"could not resume optimizer state: {e}, starting fresh")

    # LPIPS perceptual loss
    import lpips as lpips_mod
    lpips_fn = lpips_mod.LPIPS(net="vgg").to(dev).eval()
    for p in lpips_fn.parameters():
        p.requires_grad_(False)
    print(f"LPIPS(VGG) on GPU")

    # Mixed precision
    scaler = GradScaler(enabled=args.fp16)
    print(f"mixed precision (fp16): {args.fp16}")

    best = float("inf")
    t0_time = time.time()

    opt.zero_grad(set_to_none=True)

    for step in range(t_start + 1, args.steps + 1):
        idxs = [random.randrange(len(ds)) for _ in range(args.bs)]
        batch = [ds[i] for i in idxs]

        def b5(t):
            return t.unsqueeze(0) if t.dim() in (3, 4) else t

        lat = torch.cat([b5(x["latent"]) for x in batch]).to(dev, non_blocking=True)
        tgt = torch.cat([b5(x["pixels"]) for x in batch]).to(dev, non_blocking=True)

        # Downsample latent to reduce internal activation memory
        # This makes the model process smaller feature maps throughout
        if args.latent_down > 1:
            lat = F.interpolate(lat, scale_factor=1.0/args.latent_down,
                                mode="trilinear", align_corners=False)

        # Mixed precision forward
        with autocast(enabled=args.fp16):
            pred = model(lat, use_checkpoint=args.grad_ckpt)

            # Downsample output to match target resolution for loss computation
            if pred.shape[3:] != tgt.shape[3:]:
                pred = F.interpolate(pred.float(), size=tgt.shape[2:],
                                     mode="trilinear", align_corners=False)

            # Align lengths
            t_min = min(pred.shape[2], tgt.shape[2])
            pred, tgt = pred[:, :, :t_min], tgt[:, :, :t_min]

            # L1 reconstruction loss
            l1 = F.l1_loss(pred, tgt)

            # Edge-aware gradient loss
            gl = gradient_loss(pred, tgt)

            # LPIPS perceptual loss (sample frames for memory)
            bidx = torch.linspace(0, pred.shape[2] - 1,
                                  min(4, pred.shape[2])).long()
            pf = pred[:, :, bidx].permute(0, 2, 1, 3, 4).flatten(0, 1)
            tf = tgt[:, :, bidx].permute(0, 2, 1, 3, 4).flatten(0, 1)
            pl = lpips_fn(pf * 2 - 1, tf * 2 - 1).mean()

            # Multi-scale distillation loss
            b, c, t, h, w = pred.shape
            pred_flat = pred.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
            tgt_flat = tgt.permute(0, 2, 1, 3, 4).reshape(b * t, c, tgt.shape[3], tgt.shape[4])
            p2 = F.interpolate(pred_flat, scale_factor=0.5, mode="bilinear", align_corners=False)
            t2 = F.interpolate(tgt_flat, scale_factor=0.5, mode="bilinear", align_corners=False)
            dl = F.l1_loss(p2, t2)
            p4 = F.interpolate(pred_flat, scale_factor=0.25, mode="bilinear", align_corners=False)
            t4 = F.interpolate(tgt_flat, scale_factor=0.25, mode="bilinear", align_corners=False)
            dl = dl + F.l1_loss(p4, t4)

            # KL divergence
            lat_mean = lat.mean()
            lat_var = lat.var()
            kl = 0.5 * (lat_mean**2 + lat_var - 1 - torch.log(lat_var + 1e-8))

            # Combined loss (Turbo-VAED recipe)
            loss = l1 + args.lpips_wt * pl + args.distill_wt * dl + args.kl_wt * kl
            loss = loss / args.accum

        # Mixed precision backward
        scaler.scale(loss).backward()

        if step % args.accum == 0:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            sched.step()

        if step % 50 == 0 or step == 1:
            elapsed = time.time() - t0_time
            sps = (step - t_start) / elapsed if elapsed > 0 else 0
            msg = (f"[{step}/{args.steps}] l1={l1.item():.4f} "
                   f"lpips={pl.item():.4f} distill={dl.item():.4f} "
                   f"kl={kl.item():.6f} lr={opt.param_groups[0]['lr']:.2e}")
            print(msg + f" ({sps:.2f} it/s)", flush=True)

        if step % 500 == 0 or step == args.steps:
            os.makedirs(args.out, exist_ok=True)
            vloss = l1.item()
            ckpt = {
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "step": step,
                "widths": [192, 128, 96, 64],
                "val_l1": vloss,
            }
            torch.save(ckpt, f"{args.out}/wubu_taeh3_v3_last.pth")
            if vloss < best:
                best = vloss
                torch.save(ckpt, f"{args.out}/wubu_taeh3_v3_best.pth")
                print(f"  new best {best:.4f}")

    print(f"done. best l1 {best:.4f}")


if __name__ == "__main__":
    random.seed(0)
    torch.manual_seed(0)
    main()
