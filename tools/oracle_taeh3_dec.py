import sys
sys.path.insert(0, 'C:/HOT/cache')
import numpy as np, torch
from taehv import TAEHV

m = TAEHV(checkpoint_path=r'D:/models/h3_refs/taeh3.safetensors')
m.float().eval()

# normalized latent from our encoder (tae64_t22.f32 is [24][7][4][4] C-major)
z = np.fromfile(r'C:/HOT/cache/tae64_t22.f32', dtype=np.float32).reshape(24, 7, 4, 4)
zt = torch.from_numpy(z).permute(1, 0, 2, 3).unsqueeze(0)  # N T C H W
with torch.no_grad():
    frames = m.decode_video(zt, parallel=True, show_progress_bar=False)
print('oracle frames', tuple(frames.shape), 'range', float(frames.min()), float(frames.max()))
# to [3][F][H][W]
out = frames[0].permute(1, 0, 2, 3).numpy().astype(np.float32)
out.tofile(r'C:/HOT/cache/tae_orc_dec_frames.f32')
print('done')
