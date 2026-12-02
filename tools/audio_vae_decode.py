#!/usr/bin/env python3
"""Decode an H3 audio latent with the release BigVGAN audio VAE (vendor code).

Latent layout (engine dump): [84, 32] f32 with an 8-byte (rows, cols) header =
2 audio channels x 42 latent frames (channel-major), 32 latent channels each.
Denormalize with the checkpoint's latents_mean/std, then decode each channel.

Usage: audio_vae_decode.py <audio_vae.safetensors> <latent.bin> <out.wav>
"""
import json
import os
import struct
import sys
import wave

import numpy as np
import torch
from safetensors import safe_open

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "reference", "ComfyUI-RH-MiniMax-H3",
                                 "minimax_h3_nodes", "vendor"))

from minimax_h3_audio_vae import DacAudioVAE  # noqa: E402


def main():
    vae_path, lat_path, out_wav = sys.argv[1:4]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float32

    f = safe_open(vae_path, framework="pt")
    md = f.metadata() or {}
    if "minimax_h3_audio_vae" in md:
        meta = json.loads(md["minimax_h3_audio_vae"])
    else:
        # Wan2GP repack drops the metadata; fall back to the vendor defaults and read
        # latents_mean/std as tensors (they are present in this checkpoint).
        print("  checkpoint has no minimax_h3_audio_vae metadata - using vendor defaults")
        keys = set(f.keys())
        # derived from the Wan2GP repack tensors: dec_in_proj [2048,32,1] -> latent_dim 2048,
        # vae_latent_channels 32; decoder.conv_pre.weight_v [1024,2048,7] -> decoder_dim 1024;
        # bigvgan 32 kHz branch is the one with 7 upsample stages.
        meta = {"kwargs": {"vae_latent_channels": 32, "decoder_dim": 1024, "latent_dim": 2048, "sample_rate": 32000},
                "latents_mean": None, "latents_std": None}
    kw = dict(meta["kwargs"])
    print("audio VAE kwargs:", kw)
    model = DacAudioVAE(**kw).to(device, dtype).eval()

    # The vendor module keeps torch weight_norm parametrizations while the checkpoint stores the
    # old-style pair (`weight_g` magnitude / `weight_v` direction). The previous code REMOVED the
    # parametrizations, which makes the module expect a plain `weight` the checkpoint does not
    # have -- so every decoder conv kept its random init and the decoder emitted a constant
    # offset, which is exactly the "ear ringing" tone. Map the pair onto original0/original1.
    removed = 0
    sd = {}
    for k in f.keys():
        if k in ("latents_mean", "latents_std"):
            continue
        if k.startswith("encoder."):
            # only the decoder is needed and this checkpoint's encoder uses different kernel
            # sizes than the vendor module builds; loading it would abort the whole state dict
            continue
        t = f.get_tensor(k)
        if t.dtype != torch.float32:
            t = t.float()
        if k.endswith(".weight_g"):
            k = k[:-len("weight_g")] + "parametrizations.weight.original0"
            removed += 1
        elif k.endswith(".weight_v"):
            k = k[:-len("weight_v")] + "parametrizations.weight.original1"
        sd[k] = t.to(device, dtype)
    print("mapped %d weight_norm pairs onto parametrizations" % removed)

    missing, unexpected = model.load_state_dict(sd, strict=False)
    missing = [k for k in missing if not k.startswith("encoder.")]
    unexpected = [k for k in unexpected if not k.startswith("encoder.")]
    print("loaded=%d missing(non-encoder)=%d unexpected(non-encoder)=%d" % (
        len(sd), len(missing), len(unexpected)))
    if missing:
        print("MISSING:", missing[:8])

    if meta.get("latents_mean") is None and "latents_mean" in f.keys():
        meta["latents_mean"] = f.get_tensor("latents_mean").float().tolist()
        meta["latents_std"] = f.get_tensor("latents_std").float().tolist()
    if meta.get("latents_mean") is None:
        # HF publishes the per-channel denorm constants in the component config.json; the
        # Wan2GP repack drops both metadata and tensors, and decoding without them is what
        # makes the waveform ring (the latent is in normalised space).
        cfg_p = os.path.join(REPO, "reference", "MiniMax-H3", "audio_vae", "config.json")
        if os.path.exists(cfg_p):
            cfg = json.load(open(cfg_p))
            if cfg.get("latents_mean"):
                meta["latents_mean"] = cfg["latents_mean"]
                meta["latents_std"] = cfg["latents_std"]
                meta["sample_rate"] = cfg.get("sampling_rate", 32000)
                print("  denorm constants taken from %s" % cfg_p)
    if meta.get("latents_mean") is None:
        n = 32
        meta["latents_mean"] = [0.0] * n
        meta["latents_std"] = [1.0] * n
        print("  WARNING: no latents_mean/std anywhere - decoding without denormalisation")
    mean = torch.tensor(meta["latents_mean"], device=device).view(1, -1, 1)
    std = torch.tensor(meta["latents_std"], device=device).view(1, -1, 1)

    if os.environ.get("AUDIO_SYNTH"):
        # control: a latent we know the distribution of. If this also decodes to DC, the
        # decoder/layout is wrong; if it decodes to broadband, our latent is out of distribution.
        rows, cols = 84, 32
        z = np.random.default_rng(0).standard_normal((rows, cols)).astype(np.float32)
        print("  SYNTHETIC latent N(0,1) [84,32]")
    else:
        with open(lat_path, "rb") as fh:
            rows, cols = struct.unpack("ii", fh.read(8))
            z = np.frombuffer(fh.read(), dtype=np.float32).reshape(rows, cols)
        # HARD GUARD: the row count is the number of audio time steps and it is fixed by the
        # video geometry (H3_AUDIO_ROWS). A stale file from an earlier audio-disabled run holds
        # NUM_PATCHES rows of VIDEO data instead, and decoding it produces a plausible-length
        # signal of the wrong thing -- measured: 784 rows -> 392 frames/ch -> 9.80 s muxed against
        # a 0.917 s clip, which is heard as rain. Refuse instead of shipping it.
        expect = os.environ.get("AUDIO_EXPECT_ROWS")
        if expect and int(expect) != rows:
            sys.exit("AUDIO LATENT MISMATCH: %s holds %d rows, this geometry needs %d "
                     "(%.2f s of audio against %.2f s of video). The engine did not write the "
                     "audio latent for this run -- re-run with the audio stream enabled instead "
                     "of decoding a stale artefact." %
                     (lat_path, rows, int(expect), rows / 2 * 800 / 32000.0, int(expect) / 2 * 800 / 32000.0))
    # The H3 audio tokeniser is 32 latent channels that already fold stereo, so the 84 DiT
    # audio rows are 84 TIME STEPS, not 2 x 42. Splitting them channel-major scrambles the
    # timeline into something that decodes to a DC-heavy ring.
    mono = "--mono" in sys.argv[5:] or os.environ.get("AUDIO_MONO") == "1"
    n_ch = 1 if mono else meta.get("output_channel", 2)
    frames = rows // n_ch
    print("audio latent [%d, %d]: %d ch x %d frames, range [%.3f, %.3f]" % (
        rows, cols, n_ch, frames, z.min(), z.max()))

    waves = []
    with torch.no_grad():
        for c in range(n_ch):
            zc = z[c * frames:(c + 1) * frames].T  # [32, frames]
            zt = torch.from_numpy(np.ascontiguousarray(zc)).to(device, dtype).unsqueeze(0)
            zt = zt * std + mean
            out = model.decode(zt)
            w = out.reshape(-1).float().cpu().numpy()
            waves.append(w)
            print("ch%d: %d samples (%.2fs) rms %.4f" % (c, w.size, w.size / meta.get("sample_rate", kw.get("sample_rate", 32000)), float(np.sqrt((w ** 2).mean()))))

    n = min(w.size for w in waves)
    stereo = np.stack([w[:n] for w in waves], axis=1)
    peak = float(np.abs(stereo).max())
    if peak > 0:
        stereo = stereo / peak * 0.98
    pcm = (stereo * 32767.0).astype(np.int16)
    with wave.open(out_wav, "wb") as w:
        w.setnchannels(stereo.shape[1])
        w.setsampwidth(2)
        w.setframerate(int(meta.get("sample_rate", kw.get("sample_rate", 32000))))
        w.writeframes(pcm.tobytes())
    print("wrote %s (%d samples @ %d Hz)" % (out_wav, n, meta.get("sample_rate", kw.get("sample_rate", 32000))))


if __name__ == "__main__":
    main()
