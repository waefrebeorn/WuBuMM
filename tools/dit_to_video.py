"""Denormalize a native H3 DiT latent and write the C11 VAE input file.

NEVER hardcode the latent statistics: they live in the video-VAE checkpoint's
`__metadata__["minimax_h3_video_vae"]` (latents_mean / latents_std, 24 values).
This rewrite reads them from the checkpoint (the previous hardcoded arrays were
wrong past channel 2)."""

import json
import struct
import sys

import numpy as np

DEFAULT_VAE = "C:/AI_NVMe/pi3/models/vae/minimax_h3_video_vae_int8_convrot.safetensors"


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "build/h3_dit_final.bin"
    dst = sys.argv[2] if len(sys.argv) > 2 else "build/h3_vae_input.bin"
    vae = sys.argv[3] if len(sys.argv) > 3 else DEFAULT_VAE

    with open(vae, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    meta = json.loads(hdr["__metadata__"]["minimax_h3_video_vae"])
    mean = np.array(meta["latents_mean"], dtype=np.float32)
    std = np.array(meta["latents_std"], dtype=np.float32)

    with open(src, "rb") as f:
        rows, cols = struct.unpack("ii", f.read(8))
        data = np.frombuffer(f.read(), dtype=np.float32).reshape(rows, cols)
    print("DiT latent [%d,%d] range [%.4f, %.4f]" % (rows, cols, data.min(), data.max()))
    assert cols == mean.size, (cols, mean.size)

    rms = float(np.sqrt((data.astype(np.float64) ** 2).mean()))
    # h3vk2_safetensors_v2.exe denormalizes internally; a second denorm doubles
    # the latent and the VAE decodes saturated mosaic tiles.
    if rms < 1.6:
        denorm = (data * std[None, :] + mean[None, :]).astype(np.float32)
        print("raw DiT space (rms %.3f) -> denormalized" % rms)
    else:
        denorm = data.astype(np.float32)
        print("already VAE input space (rms %.3f) -> copied as-is" % rms)
    print("range [%.4f, %.4f] rms %.4f" % (
        denorm.min(), denorm.max(), float(np.sqrt((denorm.astype(np.float64) ** 2).mean()))))
    with open(dst, "wb") as f:
        f.write(struct.pack("ii", rows, cols))
        f.write(denorm.tobytes())
    print("wrote %s" % dst)


if __name__ == "__main__":
    main()

