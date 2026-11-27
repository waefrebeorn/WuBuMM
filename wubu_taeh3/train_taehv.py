"""Train the ComfyUI-native taehv architecture (11.3M, 24ch H3) as student #2.

Same cached pairs, same losses as train.py. Winner of the two architectures
(by parity.py PSNR + speed on our card) becomes the integrated checkpoint.
"""
import argparse
import os
import random
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, "D:/engines/ComfyUI")
sys.path.insert(0, "C:/Users/eman5/WuBuMM")
from data import Taeh3PairDataset  # noqa: E402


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
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--window", type=int, default=17)  # comfy arch chunks at 17
    args = ap.parse_args()

    import comfy.taesd.taehv as T
    model = T.TAEHV(latent_channels=24, latent_format=None).cuda().train()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"comfy-taehv student: {n_params/1e6:.2f}M params")

    ds = Taeh3PairDataset(args.pairs, window=args.window)
    print(f"pairs: {len(ds.files)} files")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)

    best = float("inf")
    t0 = time.time()
    for step in range(1, args.steps + 1):
        idxs = [random.randrange(len(ds)) for _ in range(args.bs)]
        batch = [ds[i] for i in idxs]
        lat = torch.stack([b["latent"] for b in batch]).cuda()
        tgt = torch.stack([b["pixels"] for b in batch]).cuda()

        pred = model.decode(lat).clamp(0, 1)
        t_min = min(pred.shape[2], tgt.shape[2])
        h = min(pred.shape[3], tgt.shape[3]); w = min(pred.shape[4], tgt.shape[4])
        pred, tgt = pred[:, :, :t_min, :h, :w], tgt[:, :, :t_min, :h, :w]

        l1 = F.l1_loss(pred, tgt)
        loss = l1 + 0.1 * gradient_loss(pred, tgt)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % 50 == 0 or step == 1:
            print(f"[{step}/{args.steps}] l1={l1.item():.4f} "
                  f"({step/(time.time()-t0):.1f} it/s)", flush=True)
        if step % 500 == 0 or step == args.steps:
            os.makedirs(args.out, exist_ok=True)
            torch.save({"model": model.state_dict(), "step": step,
                        "arch": "comfy_taehv_24"}, f"{args.out}/taehv_last.pth")
    print("done")


if __name__ == "__main__":
    random.seed(0)
    torch.manual_seed(0)
    main()
