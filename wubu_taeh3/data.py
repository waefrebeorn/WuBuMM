"""Dataset for WuBu-TAEH3 distillation.

Pairs are pre-cached as .pt files containing:
    latent: [1,24,T,h,w] float32  (real H3 sampler latents, captured via WubuLatentTap)
    pixels: [1,3,T*4,H,W] float32 (teacher decode, permuted to channels-first)

Training samples random temporal windows of length W_lat (e.g. 5) so the model
learns streaming decode at fixed chunk size; memory state resets per window.
"""
import glob
import random
import torch
from torch.utils.data import Dataset


class Taeh3PairDataset(Dataset):
    def __init__(self, pairs_dir: str, window: int = 5, min_frames: int = 2):
        self.files = sorted(glob.glob(f"{pairs_dir}/*.pt"))
        assert self.files, f"no .pt pairs in {pairs_dir}"
        self.window = window
        self.min_frames = min_frames

    def __len__(self):
        # each file yields several windows
        return len(self.files) * 8

    def __getitem__(self, idx):
        f = random.choice(self.files)
        d = torch.load(f, map_location="cpu", weights_only=True)
        lat, pix = d["latent"], d["pixels"]
        lat = lat[0] if lat.dim() == 5 else lat       # normalize FIRST: [24,T,h,w]
        pix = pix[0] if pix.dim() == 5 else pix
        t_lat = lat.shape[1]                          # time is dim 1 now
        w = min(self.window, t_lat)
        if t_lat > w:
            start = random.randint(0, t_lat - w)
            max_start = min(t_lat - w, (pix.shape[0] - (w * 4 - 3)) // 4)
            start = random.randint(0, max(0, max_start))
            lat = lat[:, start:start + w]
            pix = pix[:, start * 4:start * 4 + (w * 4 - 3)]
        return {"latent": lat.clone(), "pixels": pix.clone()}


def collect_pairs(pairs_dir):
    return len(glob.glob(f"{pairs_dir}/*.pt"))


if __name__ == "__main__":
    import sys
    ds = Taeh3PairDataset(sys.argv[1] if len(sys.argv) > 1 else "D:/WuBuMM_build/taeh3_pairs")
    print("files:", len(ds.files), "epoch size:", len(ds))
    s = ds[0]
    print("latent:", tuple(s["latent"].shape), "pixels:", tuple(s["pixels"].shape))
