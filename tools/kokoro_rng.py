"""kokoro_rng.py — make Kokoro reproducible so a C11 port can be compared bit-for-bit.

Discovery: kokoro/istftnet.py injects source noise on every call without checking `training`:

    istftnet.py:150  rand_ini  = torch.rand(f0.shape[0], f0.shape[2], ...)
    istftnet.py:205  noise     = noise_amp * torch.randn_like(sine_waves)
    istftnet.py:253  noise     = torch.randn_like(uv) * self.sine_amp / 3

Two identical forward passes therefore differ (measured: cos 0.9964), which is why the hand-rolled
path "failed" a 0.999999 gate while actually being correct. Every published Kokoro output is a
different sample from the same distribution.

Fix: replace those two RNG calls with an explicit deterministic stream (xorshift32 + Box-Muller, the
same arithmetic we will implement in C). Then the reference becomes reproducible, and the port can be
verified exactly while keeping the noise character instead of dropping it.

Verify: two patched runs must be bit-identical, and patched-vs-patched audio must still be close to a
stock run (same distribution, not garbage).
"""
import os
import sys

import torch


def make_stream(seed=0x12345678):
    """xorshift32 -> uniform (0,1) -> Box-Muller normal. Mirrored exactly in wubumm_kokoro_rng.c"""
    st = {"s": seed & 0xFFFFFFFF}

    def u32():
        x = st["s"]
        x ^= (x << 13) & 0xFFFFFFFF
        x ^= x >> 17
        x ^= (x << 5) & 0xFFFFFFFF
        st["s"] = x & 0xFFFFFFFF
        return st["s"]

    def uniform(*size, device=None, dtype=None, **kw):
        n = 1
        for d in size:
            n *= int(d)
        vals = [(u32() + 0.5) / 4294967296.0 for _ in range(n)]
        return torch.tensor(vals, dtype=torch.float32).reshape(*size)

    def normal_like(t):
        n = t.numel()
        vals = []
        while len(vals) < n:
            u1 = (u32() + 0.5) / 4294967296.0
            u2 = (u32() + 0.5) / 4294967296.0
            import math
            r = math.sqrt(-2.0 * math.log(u1))
            vals.append(r * math.cos(2.0 * math.pi * u2))
            if len(vals) < n:
                vals.append(r * math.sin(2.0 * math.pi * u2))
        return torch.tensor(vals[:n], dtype=torch.float32).reshape(t.shape)

    def reseed():
        st["s"] = seed & 0xFFFFFFFF

    return uniform, normal_like, reseed


def cos(a, b):
    a = a.double().ravel()
    b = b.double().ravel()
    n = min(a.numel(), b.numel())
    a, b = a[:n], b[:n]
    return float((a @ b) / (a.norm() * b.norm()))


def main():
    ROOT = r"C:/Users/eman5/WuBuMM"
    KOK = os.path.join(ROOT, "models", "kokoro")
    from kokoro import KModel

    m = KModel(config=os.path.join(KOK, "config.json"),
               model=os.path.join(KOK, "kokoro-v1_0.pth"))
    m.eval()
    voice = torch.load(os.path.join(KOK, "voices", "af_heart.pt"), map_location="cpu",
                       weights_only=True)
    ph = "həlˈoʊ ðɪs ɪz ɐ tˈɛst ʌv kˈoʊkɚɹoʊ"
    ids = [m.vocab.get(p) for p in ph]
    ids = [i for i in ids if i is not None]
    input_ids = torch.LongTensor([[0, *ids, 0]])
    ref_s = voice[input_ids.shape[1]]

    with torch.no_grad():
        stock1, _ = m.forward_with_tokens(input_ids, ref_s, 1.0)
        stock2, _ = m.forward_with_tokens(input_ids, ref_s, 1.0)
    print(f"stock run1 vs run2      : cos {cos(stock1, stock2):.9f}  identical={torch.equal(stock1, stock2)}")

    real_rand, real_randn_like = torch.rand, torch.randn_like
    uniform, normal_like, reseed = make_stream(0x12345678)
    torch.rand = uniform
    torch.randn_like = normal_like
    try:
        with torch.no_grad():
            reseed(); p1, d1 = m.forward_with_tokens(input_ids, ref_s, 1.0)
            reseed(); p2, d2 = m.forward_with_tokens(input_ids, ref_s, 1.0)
    finally:
        torch.rand, torch.randn_like = real_rand, real_randn_like

    print(f"patched run1 vs run2    : cos {cos(p1, p2):.9f}  identical={torch.equal(p1, p2)}")
    print(f"patched vs stock (same distribution, not expected equal): cos {cos(p1, stock1):.9f}")
    print(f"durations equal         : {torch.equal(d1, d2)}")

    ok = torch.equal(p1, p2)
    print("\n" + ("OK: deterministic stream reproduces exactly -> usable as a 1:1 target"
                  if ok else "FAIL: still non-deterministic"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
