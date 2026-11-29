"""kokoro_dec_stages.py — intermediate dumps for Kokoro's decoder + generator.

The decoder is the largest remaining piece, so the C port needs targets at every internal boundary
rather than only the final 61,800-sample waveform:
  dec_encode   [1024, 103]  after AdainResBlk1d(514 -> 1024)
  dec_decode   [ 512, 206]  after the four decode blocks (last one upsamples x2)
  gen_pre      [ 128, 12360] after the generator's upsample+resblock loop
  gen_post     [  22, 12360] after conv_post (spec is exp of the first 11, phase sin of the last 11)
  gen_spec     [  11, 12360], gen_phase [11, 12360]

asr is the frame-aligned TEXT encoder output (512 wide) - a different tensor from `en` (640 wide),
which is what the F0/N heads consume. Reconstructing both from the existing dumps avoids re-running
the whole pipeline.
"""
import os
import sys

import torch
import torch.nn.functional as F

ROOT = r"C:/Users/eman5/WuBuMM"
KOK = os.path.join(ROOT, "models", "kokoro")
OUT = os.environ.get("KOKORO_OUT", os.path.join(ROOT, "build", "kokoro"))


def load(tag):
    with open(os.path.join(OUT, f"ref_{tag}.bin"), "rb") as f:
        a = int.from_bytes(f.read(4), "little")
        b = int.from_bytes(f.read(4), "little")
        buf = f.read()
    return torch.frombuffer(bytearray(buf), dtype=torch.float32).reshape(a, b).clone()


def dump(tag, t):
    t = t.detach().float().cpu().contiguous()
    if t.dim() == 1:
        t = t.unsqueeze(0)
    with open(os.path.join(OUT, f"ref_{tag}.bin"), "wb") as f:
        f.write(int(t.shape[0]).to_bytes(4, "little"))
        f.write(int(t.shape[1]).to_bytes(4, "little"))
        f.write(t.numpy().tobytes())
    print(f"  ref_{tag:11s} {tuple(t.shape)}  rms {t.pow(2).mean().sqrt().item():.6f}")


def main():
    from kokoro import KModel

    m = KModel(config=os.path.join(KOK, "config.json"),
               model=os.path.join(KOK, "kokoro-v1_0.pth"))
    m.eval()

    tenc = load("tenc")        # [512,36]
    f0 = load("f0")            # [1,206]
    n = load("n")              # [1,206]
    style = load("style")      # [1,128]

    T = tenc.shape[1]
    # rebuild the alignment exactly as model.py does
    durs = load("pred_dur") if os.path.exists(os.path.join(OUT, "ref_pred_dur.bin")) else None
    aln = torch.zeros(T, 0)
    # use the recorded per-token durations (int32 dump)
    with open(os.path.join(OUT, "ref_pred_dur.bin"), "rb") as f:
        a = int.from_bytes(f.read(4), "little")
        b = int.from_bytes(f.read(4), "little")
        durs = torch.frombuffer(bytearray(f.read()), dtype=torch.int32).reshape(a, b).clone()
    NFR = int(durs.sum().item())
    trg = torch.zeros(T, NFR)
    c = 0
    for i, dur in enumerate(durs[0].tolist()):
        for _ in range(int(dur)):
            trg[i, c] = 1
            c += 1
    aln = trg.unsqueeze(0)                       # [1,T,F]

    asr = (tenc.unsqueeze(0) @ aln)               # [1,512,F]
    F0 = f0.unsqueeze(0)                          # [1,1,206] is not right: f0 is [1,206]
    F0p = f0.view(1, 1, -1)
    Np = n.view(1, 1, -1)
    s = style

    dec = m.decoder
    rec = {}

    def hook(name):
        def fn(mod, inp, out):
            t = out[0] if isinstance(out, (tuple, list)) else out
            rec[name] = t.detach()
        return fn

    hs = [dec.encode.register_forward_hook(hook("dec_encode"))]
    for i, blk in enumerate(dec.decode):
        hs.append(blk.register_forward_hook(hook(f"dec_decode{i}")))
    hs.append(dec.generator.register_forward_hook(hook("gen_out")))

    with torch.no_grad():
        # replicate Decoder.forward so each block's output is visible
        Fc = dec.F0_conv(F0p)
        Nc = dec.N_conv(Np)
        x = torch.cat([asr, Fc, Nc], axis=1)
        x = dec.encode(x, s)
        dump("dec_encode", x[0])
        asr_res = dec.asr_res(asr)
        res = True
        for blk in dec.decode:
            if res:
                x = torch.cat([x, asr_res, Fc, Nc], axis=1)
            x = blk(x, s)
            if blk.upsample_type != "none":
                res = False
        dump("dec_decode", x[0])

        # generator internals
        #
        # SineGen adds an UNSEEDED noise term:  sine*uv + noise_amp*randn_like(sine), with
        # noise_amp = uv*0.003 + (1-uv)*sine_amp/3. Two runs of the same input give different
        # harmonics (rms drifted 1.376243 -> 1.376949), so a bit-exact comparison is impossible
        # unless the noise is disabled. We zero randn on BOTH sides for parity and treat the noise
        # as the intentional randomness it is.
        g = dec.generator
        f0u = g.f0_upsamp(f0[:, None]).transpose(1, 2)
        # TWO RNGs feed the source, not one:
        #   randn_like  -> the additive noise term
        #   torch.rand  -> rand_ini, the initial phase of each of the 8 harmonics
        #                (rand_ini[:,0] is zeroed by the code, so only the fundamental is deterministic)
        # capture the sine generator's internals: phase and sines for the fundamental
        from kokoro.istftnet import SineGen as _SG
        _orig_f02sine = _SG._f02sine

        def _f02sine_wrap(self, f0_values):
            out = _orig_f02sine(self, f0_values)
            try:
                dump("src_sines_all", out[0].transpose(0, 1).reshape(9, -1))
                # reproduce the phase path with torch ops so the C side has something exact to
                # compare each interpolation against
                rad = (f0_values / self.sampling_rate) % 1
                rad2 = F.interpolate(rad.transpose(1, 2), scale_factor=1 / self.upsample_scale,
                                     mode="linear").transpose(1, 2)
                ph = torch.cumsum(rad2, dim=1) * 2 * torch.pi
                ph2 = F.interpolate(ph.transpose(1, 2) * self.upsample_scale,
                                    scale_factor=self.upsample_scale, mode="linear").transpose(1, 2)
                dump("src_rad_f", rad2[0, :, 0].reshape(1, -1))
                dump("src_phase_f", ph[0, :, 0].reshape(1, -1))
                dump("src_phase_up", ph2[0, :, 0].reshape(1, -1))
            except Exception as e:
                print("  (sines capture failed:", type(e).__name__, ")")
            return out

        _SG._f02sine = _f02sine_wrap

        _orig_randn, _orig_rand = torch.randn_like, torch.rand
        torch.randn_like = lambda t, *a, **k: torch.zeros_like(t)
        torch.rand = lambda *a, **k: torch.zeros(*(a if a else k.get("size", (1,))))
        try:
            har_source, _noise, _uv = g.m_source(f0u)
        finally:
            torch.randn_like, torch.rand = _orig_randn, _orig_rand
        har_source = har_source.transpose(1, 2).squeeze(1)
        dump("gen_src", har_source[0])
        har_spec, har_phase = g.stft.transform(har_source)
        har = torch.cat([har_spec, har_phase], dim=1)
        dump("gen_har", har[0])
        xx = x
        for i in range(g.num_upsamples):
            xx = F.leaky_relu(xx, negative_slope=0.1)
            xs_ = g.noise_convs[i](har)
            if i == 0:
                dump("gen_nconv0", xs_[0])
            xs_ = g.noise_res[i](xs_, s)
            if i == 0:
                dump("gen_noise0", xs_[0])
            xx = g.ups[i](xx)
            if i == 0:
                dump("gen_ups0", xx[0])
            if i == g.num_upsamples - 1:
                xx = g.reflection_pad(xx)
            xx = xx + xs_
            if i == 0:
                dump("gen_s0pre", xx[0])
            acc = None
            for j in range(g.num_kernels):
                r = g.resblocks[i * g.num_kernels + j](xx, s)
                acc = r if acc is None else acc + r
            xx = acc / g.num_kernels
            if i == 0:
                dump("gen_s0", xx[0])
        dump("gen_pre", xx[0])
        xx = F.leaky_relu(xx)
        xx = g.conv_post(xx)
        dump("gen_post", xx[0])
        spec = torch.exp(xx[:, :g.post_n_fft // 2 + 1, :])
        phase = torch.sin(xx[:, g.post_n_fft // 2 + 1:, :])
        dump("gen_spec", spec[0])
        dump("gen_phase", phase[0])
        audio = g.stft.inverse(spec, phase)
        print("  audio samples:", audio.numel())
        dump("gen_audio", audio.reshape(1, -1))

    for h in hs:
        h.remove()
    return 0


if __name__ == "__main__":
    sys.exit(main())
