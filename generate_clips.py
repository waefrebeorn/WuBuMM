#!/usr/bin/env python3
"""Generate 10 clips with different seeds, unpatchify, and save for VAE decode."""
import ctypes, time, random, struct

lib = ctypes.CDLL('./build/wubumm_h3.dll')
lib.h3_init(ctypes.c_char_p(b'build/h3_q8_weights'))

tokens = 4; hidden = 5376; n = tokens * hidden
CLIPS = 10

# Unpatchify parameters
patch_t, patch_h, patch_w = 1, 2, 2
T, H_lat, W_lat = 1, 2, 2  # For SEQ=4: T=1, H=2, W=2
channels = 24  # 96 / (1*2*2) = 24
out_T = T * patch_t  # 1
out_H = H_lat * patch_h  # 4
out_W = W_lat * patch_w  # 4

for clip_idx in range(CLIPS):
    random.seed(clip_idx * 42 + 7)
    latents = (ctypes.c_float * n)(*([random.gauss(0, 14.6) for _ in range(n)]))
    out_dim = ctypes.c_int(0)
    t0 = time.time()
    ret = lib.h3_denoise(latents, tokens, hidden, 4, ctypes.c_float(14.6), ctypes.c_float(0.01), ctypes.byref(out_dim))
    t1 = time.time()
    out_val = out_dim.value
    nan_count = sum(1 for i in range(tokens * out_val) if latents[i] != latents[i])
    print(f'Clip {clip_idx}: {t1-t0:.1f}s NaN={nan_count}/{tokens*out_val}')

    # Unpatchify: [tokens, 96] -> [T, H_lat, W_lat, C] -> [out_T, out_H, out_W, channels]
    output = []
    for t in range(T):
        for pt in range(patch_t):
            for h in range(H_lat):
                for ph in range(patch_h):
                    for w in range(W_lat):
                        for pw in range(patch_w):
                            token_idx = t * H_lat * W_lat + h * W_lat + w
                            val_idx = token_idx * out_val
                            for c in range(channels):
                                idx = val_idx + c * (patch_t * patch_h * patch_w) + pt * (patch_h * patch_w) + ph * patch_w + pw
                                output.append(latents[idx])

    latent_file = f'build/h3_latents_clip{clip_idx}.bin'
    with open(latent_file, 'wb') as f:
        f.write(struct.pack('iiii', out_T, out_H, out_W, channels))
        f.write(struct.pack(f'{len(output)}f', *output))

lib.h3_cleanup()
print('All clips generated!')
