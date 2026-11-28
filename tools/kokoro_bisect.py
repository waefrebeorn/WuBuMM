"""kokoro_bisect.py — why does the hand-rolled path differ from KModel at cos 0.996?

Before porting anything, the dumps must reproduce the reference exactly. Two candidates:
(a) the decoder is non-deterministic in this build (dropout not disabled), or
(b) one of my intermediate tensors differs from the reference's.

Test (a) directly: call the decoder twice on identical inputs. Then bisect (b) by feeding the
reference's own intermediates into the decoder.
"""
import os
import sys

import torch

ROOT = r"C:/Users/eman5/WuBuMM"
KOK = os.path.join(ROOT, "models", "kokoro")
PHONEMES = "həlˈoʊ ðɪs ɪz ɐ tˈɛst ʌv kˈoʊkɚɹoʊ"


def cos(a, b):
    a = a.double().ravel()
    b = b.double().ravel()
    return float((a @ b) / (a.norm() * b.norm()))


def main():
    from kokoro import KModel

    m = KModel(config=os.path.join(KOK, "config.json"),
               model=os.path.join(KOK, "kokoro-v1_0.pth"))
    m.eval()
    print("training mode?", m.training, "| decoder.training?", m.decoder.training)
    for name, mod in m.named_modules():
        if isinstance(mod, torch.nn.Dropout) and mod.training:
            print("  dropout still training in:", name)

    voice = torch.load(os.path.join(KOK, "voices", "af_heart.pt"), map_location="cpu",
                       weights_only=True)
    ids = [m.vocab.get(p) for p in PHONEMES]
    ids = [i for i in ids if i is not None]
    input_ids = torch.LongTensor([[0, *ids, 0]])
    T = input_ids.shape[1]
    ref_s = voice[T]

    with torch.no_grad():
        a1, d1 = m.forward_with_tokens(input_ids, ref_s, 1.0)
        a2, d2 = m.forward_with_tokens(input_ids, ref_s, 1.0)
    print(f"\nref run1 vs run2: cos {cos(a1, a2):.9f}  max|d| {float((a1-a2).abs().max()):.3e}"
          f"  identical={torch.equal(a1, a2)}")

    # now my hand-rolled stages, then feed them to the decoder
    input_lengths = torch.full((1,), T, dtype=torch.long)
    pos = torch.arange(T).unsqueeze(0)
    text_mask = torch.gt(pos + 1, input_lengths.unsqueeze(1))
    with torch.no_grad():
        bert_dur = m.bert(input_ids, attention_mask=(~text_mask).int())
        d_en = m.bert_encoder(bert_dur).transpose(-1, -2)
        s = ref_s[:, 128:]
        d = m.predictor.text_encoder(d_en, s, input_lengths, text_mask)
        print(f"d shape {tuple(d.shape)}   d_en shape {tuple(d_en.shape)}")
        x, _ = m.predictor.lstm(d)
        duration = torch.sigmoid(m.predictor.duration_proj(x)).sum(-1)
        pred_dur = torch.round(duration).clamp(min=1).long().squeeze()
        print("pred_dur sum", int(pred_dur.sum()))
        indices = torch.repeat_interleave(torch.arange(T), pred_dur)
        F = indices.shape[0]
        aln = torch.zeros((T, F))
        aln[indices, torch.arange(F)] = 1
        aln = aln.unsqueeze(0)
        en = d.transpose(-1, -2) @ aln
        F0, N = m.predictor.F0Ntrain(en, s)
        t_en = m.text_encoder(input_ids, input_lengths, text_mask)
        asr = t_en @ aln
        print(f"en {tuple(en.shape)} asr {tuple(asr.shape)} F0 {tuple(F0.shape)}")
        mine = m.decoder(asr, F0, N, ref_s[:, :128]).squeeze()
    n = min(mine.numel(), a1.numel())
    print(f"decoder(mine) vs KModel audio: cos {cos(mine[:n], a1.squeeze()[:n]):.9f}"
          f"  lens {mine.numel()} vs {a1.numel()}")

    # does the reference actually use my F0/N and asr? re-run its exact call with hooks
    captured = {}
    def grab(name):
        def hook(mod, inp, out):
            captured[name] = (tuple(x.shape) for x in inp if torch.is_tensor(x))
        return hook
    m.decoder.register_forward_hook(grab("decoder"))
    with torch.no_grad():
        m.forward_with_tokens(input_ids, ref_s, 1.0)
    print("reference decoder input shapes:", captured.get("decoder"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
