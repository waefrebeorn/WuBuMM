"""WuBu-TAEH3 decoder architecture.

Design notes (derived from taehv lineage, H3 latent spec):
- Latent [B, 24, T, H/16, W/16] -> pixels [B, 3, T*4, H, W] in [0,1].
- Temporal upsample x4 via two TGrow stages; spatial upsample x16 via
  three nearest-2x stages + final PixelShuffle(2) head.
- DESIGN RULE (learned the hard way): CausalMemBlocks never change channel count.
  Channel transitions happen only in plain projection convs between memory stages,
  so the threaded temporal memory always matches the current width.
- Widths modest: ~6M params fp32 (~25MB) — sits in VRAM alongside everything else
  on an 8GB card, and decode cost is linear in frames (streaming causal).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as ckpt


def conv3x3(n_in, n_out, stride=1):
    return nn.Conv2d(n_in, n_out, 3, padding=1, stride=stride)


class Clamp(nn.Module):
    """taehv-style bounded output head."""

    def forward(self, x):
        return torch.tanh(x / 3.0) * 3.0


class CausalMemBlock(nn.Module):
    """Spatial conv block with a causal temporal memory stream.

    n_in MUST equal n_out: memory threading assumes constant width. Channel
    changes belong to ProjConv layers placed between memory blocks.

    Memory is the previous frame's post-activation features (causal: never sees
    future frames), enabling single-pass streaming decode of long clips.
    """

    def __init__(self, n_f):
        super().__init__()
        self.conv = nn.Sequential(
            conv3x3(n_f * 2, n_f), nn.SiLU(inplace=True),
            conv3x3(n_f, n_f), nn.SiLU(inplace=True),
            conv3x3(n_f, n_f),
        )
        self.skip = nn.Identity()

    def forward(self, x, mem):
        # x, mem: [B, C, H, W]; mem is previous-frame features (zeros at t=0)
        return self.conv(torch.cat([x, mem], dim=1)) + x


class ProjConv(nn.Module):
    """Plain channel-changing projection (no memory)."""

    def __init__(self, n_in, n_out):
        super().__init__()
        self.conv = conv3x3(n_in, n_out)

    def forward(self, x):
        return self.conv(x)


class TGrow(nn.Module):
    """Temporal grow x2 on [B, T, C, H, W] via pixel-rearrange + 1x1 mix."""

    def __init__(self, n_f):
        super().__init__()
        self.conv = nn.Conv2d(n_f, n_f * 2, 1, bias=False)

    def forward(self, x):
        b, t, c, h, w = x.shape
        xf = x.reshape(b * t, c, h, w)
        xf = self.conv(xf)                       # [B*T, 2C, H, W]
        c2 = c * 2
        xf = xf.reshape(b, t, c2, h, w)
        lo, hi = xf.chunk(2, dim=2)              # split channels as odd/even frames
        out = torch.stack([lo, hi], dim=2).reshape(b, t * 2, c, h, w)
        return out


def _up2(x):
    """Spatial 2x nearest upsample on [B, T, C, H, W]."""
    b, t, c, h, w = x.shape
    x = F.interpolate(x.reshape(b * t, c, h, w), scale_factor=2.0, mode="nearest")
    return x.reshape(b, t, c, h * 2, w * 2)


class WubuTaeh3(nn.Module):
    """WuBu tiny decoder for MiniMax H3 video latents.

    decode: [B, 24, Lt, Hl, Wl] -> [B, 3, Lt*4, Hl*16, Wl*16] in [0,1].
    """

    LATENT_CHANNELS = 24
    TEMPORAL_UPSCALE = 4
    SPATIAL_UPSCALE = 16

    def __init__(self, widths=(192, 128, 96, 64)):
        super().__init__()
        w0, w1, w2, w3 = widths
        # stem: fuse 24ch latents at low res
        self.stem = ProjConv(24, w0)
        # stage A: refine @ latent res (constant width -> pure memory blocks)
        self.a = nn.ModuleList([CausalMemBlock(w0), CausalMemBlock(w0)])
        # project down before stage B (widths change outside memblocks!)
        self.proj_ab = ProjConv(w0, w1)
        self.b = nn.ModuleList([CausalMemBlock(w1)])
        self.grow_a = TGrow(w1)                  # temporal x2
        self.proj_bc = ProjConv(w1, w2)
        self.c = nn.ModuleList([CausalMemBlock(w2)])
        self.up_b = True                         # spatial x2 (marker; handled in fwd)
        self.grow_b = TGrow(w2)                  # temporal x2 (total x4)
        self.proj_cd = ProjConv(w2, w3)
        self.d = nn.ModuleList([CausalMemBlock(w3)])
        self.up_c = True                         # spatial x2
        self.up_d = True                         # spatial x2
        # head: spatial x2 more => total x16; 12ch -> PixelShuffle(2) -> 3ch
        self.head = nn.Sequential(
            conv3x3(w3, 12), nn.SiLU(inplace=True),
            nn.PixelShuffle(2),
            Clamp(),
        )

    def _run_blocks(self, blocks, x):
        """Run CausalMemBlocks over [B,T,C,H,W] threading causal memory across time."""
        for blk in blocks:
            if not isinstance(blk, CausalMemBlock):
                continue
            b, t, c, h, w = x.shape
            xf = x.reshape(b * t, c, h, w)
            outs = []
            mem = torch.zeros_like(xf[:b])
            for ti in range(t):
                cur = xf[ti * b:(ti + 1) * b]
                y = blk(cur, mem)
                mem = y.detach()
                outs.append(y)
            x = torch.stack(outs, dim=1)
        return x

    def _proj(self, proj, x):
        b, t, c, h, w = x.shape
        return proj(x.reshape(b * t, c, h, w)).reshape(b, t, -1, h, w)

    def _stage_a(self, x):
        x = self._run_blocks(self.a, x)
        return self._proj(self.proj_ab, x)

    def _stage_b(self, x):
        x = self._run_blocks(self.b, x)
        x = self.grow_a(x)
        return self._proj(self.proj_bc, x)

    def _stage_c(self, x):
        x = self._run_blocks(self.c, x)
        x = _up2(x)
        x = self.grow_b(x)
        return self._proj(self.proj_cd, x)

    def _stage_d(self, x):
        return self._run_blocks(self.d, x)

    def forward(self, z, use_checkpoint=False):
        """z: [B, 24, Lt, Hl, Wl] -> [B, 3, Lt*4, Hl*16, Wl*16] in [0,1]."""
        b, c, lt, hl, wl = z.shape
        x = z.movedim(1, 2)                      # [B, Lt, 24, Hl, Wl]
        x = self._proj(self.stem, x)

        if use_checkpoint:
            # Gradient checkpointing per stage: each stage's activations are
            # recomputed during backward. Peak memory = largest single stage
            # (~500MB for stage C) instead of sum of all stages (~2.8GB).
            x = ckpt.checkpoint(self._stage_a, x, use_reentrant=False)
            x = ckpt.checkpoint(self._stage_b, x, use_reentrant=False)
            x = ckpt.checkpoint(self._stage_c, x, use_reentrant=False)
            x = ckpt.checkpoint(self._stage_d, x, use_reentrant=False)
        else:
            x = self._stage_a(x)
            x = self._stage_b(x)
            x = self._stage_c(x)
            x = self._stage_d(x)
        x = _up2(x)                              # spatial x4
        x = _up2(x)                              # spatial x8

        b2, t2, c2, h2, w2 = x.shape
        x = self.head(x.reshape(b2 * t2, c2, h2, w2))
        _, _, hh, ww = x.shape
        return x.reshape(b, t2, 3, hh, ww).permute(0, 2, 1, 3, 4).clamp(0, 1)


if __name__ == "__main__":
    m = WubuTaeh3()
    n_params = sum(p.numel() for p in m.parameters())
    print(f"params: {n_params/1e6:.1f}M")
    z = torch.randn(1, 24, 9, 22, 38)
    import time
    t0 = time.time()
    with torch.no_grad():
        y = m(z)
    print("out:", tuple(y.shape), "cpu fwd:", round(time.time()-t0, 2), "s")
    assert y.shape == (1, 3, 36, 352, 608), y.shape
    assert 0 <= y.min() and y.max() <= 1
    print("shape+range OK")
