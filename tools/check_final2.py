import numpy as np
from safetensors import safe_open

H, VC = 5376, 96
CK = 'C:/AI_NVMe/pi3/models/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors'
f = safe_open(CK, 'pt')
nw = f.get_tensor('final_layer.norm.weight').float().numpy()
aw = f.get_tensor('final_layer.adaln_proj.linear.weight').float().numpy()
ab = f.get_tensor('final_layer.adaln_proj.linear.bias').float().numpy()
wo = f.get_tensor('final_layer.video_out.weight').float().numpy()
bo = f.get_tensor('final_layer.video_out.bias').float().numpy()
print('norm w rms %.4f  video_out w rms %.4f' % (np.sqrt((nw ** 2).mean()), np.sqrt((wo ** 2).mean())))

emb = np.fromfile('build/vulkan_final_emb.bin', dtype=np.float32)
p = (ab + aw @ emb).astype(np.float32)
print('final adaln: shift[0]=%.4f scale[0]=%.4f  (1+scale) mean %.4f  shift rms %.3f'
      % (p[0], p[H], (1.0 + p[H:]).mean(), np.sqrt((p[:H] ** 2).mean())))

x = np.fromfile('build/vulkan_final_x.bin', dtype=np.float32).reshape(-1, H)
print('x rows', x.shape[0])
xv = x[-784:]
ss = (xv.astype(np.float64) ** 2).mean(1, keepdims=True).astype(np.float32)
h = xv / np.sqrt(ss + 1e-5) * nw * (1.0 + p[H:]) + p[:H]
v = h @ wo.T + bo
print('REFERENCE velocity: rms %.5f mean %.5f   (engine printed rms 0.64878 mean 0.10739)'
      % (np.sqrt((v.astype(np.float64) ** 2).mean()), v.astype(np.float64).mean()))
