"""Dataset for WuBu-TAEH3 distillation — memory-efficient version.

Based on Turbo-VAED (AAAI 2026) best practices:
- Train at 256x256 (not full res)
- Use ~17 frame sequences (not 124)
- Downsample on-the-fly to save disk + memory

Pairs are pre-cached as .pt files containing:
    latent: [1,24,T,h,w] float32  (real H3 sampler latents)
    pixels: [1,3,T*4,H,W] float32 (teacher decode, channels-first)
"""
import glob
import random
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


class Taeh3PairDataset(Dataset):
    def __init__(self, pairs_dir: str, window: int = 17, min_frames: int = 4,
                 resolution: int = 256):
        self.files = sorted(glob.glob(f"{pairs_dir}/*.pt"))
        assert self.files, f"no .pt pairs in {pairs_dir}"
        self.window = window
        self.min_frames = min_frames
        self.resolution = resolution

    def __len__(self):
        return len(self.files) * 8

    def __getitem__(self, idx):
        f = random.choice(self.files)
        d = torch.load(f, map_location="cpu", weights_only=True)
        lat, pix = d["latent"], d["pixels"]
        lat = lat[0] if lat.dim() == 5 else lat       # [24,T,h,w]
        pix = pix[0] if pix.dim() == 5 else pix       # [3,T*4,H,W]

        # Temporal windowing
        t_lat = lat.shape[1]
        w = min(self.window, t_lat)
        if t_lat > w:
            start = random.randint(0, t_lat - w)
            max_start = min(t_lat - w, (pix.shape[0] - (w * 4 - 3)) // 4)
            start = random.randint(0, max(0, max_start))
            lat = lat[:, start:start + w]
            pix = pix[:, start * 4:start * 4 + (w * 4 - 3)]

        # Resolution downsampling (Turbo-VAED trains at 256x256)
        # resolution=-1 means no downsampling (full res)
        if self.resolution > 0:
            h, w = pix.shape[2], pix.shape[3]
            if h > self.resolution or w > self.resolution:
                scale = min(self.resolution / h, self.resolution / w)
                new_h, new_w = int(h * scale), int(w * scale)
                # Round to 16 for clean latent-space alignment
                new_h = max(16, (new_h // 16) * 16)
                new_w = max(16, (new_w // 16) * 16)
                pix = F.interpolate(pix, size=(new_h, new_w),
                                    mode="bilinear", align_corners=False)

        return {"latent": lat.clone(), "pixels": pix.clone()}


def collect_pairs(pairs_dir):
    return len(glob.glob(f"{pairs_dir}/*.pt"))


if __name__ == "__main__":
    import sys
    ds = Taeh3PairDataset(sys.argv[1] if len(sys.argv) > 1 else "D:/WuBuMM_build/h3_latents")
    print("files:", len(ds.files), "epoch size:", len(ds))
    s = ds[0]
    print("latent:", tuple(s["latent"].shape), "pixels:", tuple(s["pixels"].shape))
