"""Teacher wrapper: run the official MiniMax H3 video VAE via ComfyUI's loader.

Strategy: import ComfyUI's comfy package (path insert) and use its own memory
management. Teacher runs in eval + no-grad; we only need decode(latent)->pixels
as distillation labels. On the 8GB card the teacher (~5GB fp16) fits alongside
our 4.2M-param student.
"""
import sys
import torch

COMFY = "D:/engines/ComfyUI"


def _ensure_comfy_path():
    if COMFY not in sys.path:
        sys.path.insert(0, COMFY)


class TeacherVAE:
    """Official H3 video VAE loaded through ComfyUI's sd.VAE machinery."""

    def __init__(self, vae_file: str = "minimax_h3_video_vae_fp16.safetensors",
                 device: str = "cuda"):
        _ensure_comfy_path()
        import folder_paths  # noqa: E402  (ComfyUI root on sys.path)
        import comfy.sd      # noqa: E402
        import comfy.utils   # noqa: E402
        path = folder_paths.get_full_path_or_raise("vae", vae_file)
        sd, metadata = comfy.utils.load_torch_file(path, return_metadata=True)
        self.vae = comfy.sd.VAE(sd=sd, metadata=metadata)
        self.device = device

    @torch.no_grad()
    def decode(self, latent_bcthw: torch.Tensor) -> torch.Tensor:
        """[B,24,T,h,w] latent -> [B,3,T*4,H,W] pixels in [0,1]."""
        # move underlying decoder weights straight to GPU (plain nn.Module move;
        # ComfyUI VAE wrapper manages this via nodes in production, we do it here)
        m = self.vae.first_stage_model
        m.to(self.device)
        lat = latent_bcthw.to(self.device)
        out = self.vae.decode(lat)
        out = out.float().clamp(0, 1)
        m.cpu()
        torch.cuda.empty_cache()
        return out


if __name__ == "__main__":
    t = TeacherVAE()
    z = torch.randn(1, 24, 5, 22, 38)
    y = t.decode(z)
    print("teacher out:", tuple(y.shape), float(y.min()), float(y.max()))
