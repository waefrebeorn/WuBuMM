"""kokoro_ref.py — reference stage dumper for the C11 Kokoro port.

Same method that took the H3 audio VAE to 1:1: never compare end-to-end audio first. Replicate the
reference forward by hand, dump every intermediate, and assert that the hand-rolled path reproduces
KModel.forward bit-for-bit. Then the C port has a target per stage and one diff localises a defect.

Reference order (kokoro/model.py forward_with_tokens, verified by reading the installed source):
    input_ids = [0, *vocab[p] for p in phonemes, 0]
    bert_dur = bert(input_ids, attention_mask)          # last_hidden_state [1,T,768]
    d_en     = bert_encoder(bert_dur).transpose(-1,-2)  # [1,512,T]
    s        = ref_s[:, 128:]                           # style
    d        = predictor.text_encoder(d_en, s, lengths, mask)
    x,_      = predictor.lstm(d)
    duration = sigmoid(duration_proj(x)).sum(-1)/speed   # frames per token
    pred_dur = round(duration).clamp(min=1)
    en       = d.T @ align ;  F0,N = predictor.F0Ntrain(en, s)
    t_en     = text_encoder(input_ids, lengths, mask)
    asr      = t_en @ align
    audio    = decoder(asr, F0_pred, N_pred, ref_s[:, :128])

Writes build/kokoro/ref_<stage>.bin with {int32 C, int32 T, float32[C*T]} (int32 files are noted).
"""
import json
import os
import struct
import sys

import torch

sys.path.insert(0, r"C:/Users/eman5/WuBuMM/tools")
from kokoro_rng import make_stream   # deterministic noise stream, mirrored in C

ROOT = r"C:/Users/eman5/WuBuMM"
OUT = os.environ.get("KOKORO_OUT", os.path.join(ROOT, "build", "kokoro"))
KOK = os.path.join(ROOT, "models", "kokoro")
DEFAULT_PHONEMES = "həlˈoʊ ðɪs ɪz ɐ tˈɛst ʌv kˈoʊkɚɹoʊ"
PHONEMES = os.environ.get("KOKORO_PHONEMES", DEFAULT_PHONEMES)


def dump(tag, arr, as_int=False):
    a = arr.detach().cpu()
    if a.ndim == 1:
        a = a.unsqueeze(0)
    if a.ndim == 3:                      # [1, C, T]
        a = a[0]
    elif a.ndim == 2 and a.shape[0] == 1:
        a = a[0].unsqueeze(0)
    c, t = a.shape
    p = os.path.join(OUT, f"ref_{tag}.bin")
    with open(p, "wb") as f:
        f.write(struct.pack("ii", c, t))
        if as_int:
            f.write(a.to(torch.int32).numpy().tobytes())
        else:
            f.write(a.to(torch.float32).contiguous().numpy().tobytes())
    rms = "" if as_int else f" rms {float(a.float().pow(2).mean().sqrt()):.6f}"
    print(f"  ref_{tag:<10} [{c:4d},{t:5d}]{rms}")


def main():
    os.makedirs(OUT, exist_ok=True)
    from kokoro import KModel

    m = KModel(config=os.path.join(KOK, "config.json"),
               model=os.path.join(KOK, "kokoro-v1_0.pth"))
    m.eval()

    voice = torch.load(os.path.join(KOK, "voices", "af_heart.pt"), map_location="cpu",
                       weights_only=True)
    print(f"voice af_heart: {tuple(voice.shape)}")

    ids = [m.vocab.get(p) for p in PHONEMES]
    ids = [i for i in ids if i is not None]
    input_ids = torch.LongTensor([[0, *ids, 0]])
    T = input_ids.shape[1]
    # voice[T] is already [1, 256]: the two 128-halves are style and prosody. Do NOT unsqueeze.
    ref_s = voice[T]                         # KPipeline picks voice[len(tokens)]
    print(f"tokens={T} (incl. 2 pads), ref_s={tuple(ref_s.shape)}")

    # Kokoro's iSTFTNet injects source noise on every call regardless of eval(), so two stock runs
    # differ at cos ~0.9955. Install the deterministic stream first, or the dumps are not a target.
    uniform, normal_like, reseed = make_stream(0x12345678)
    real_rand, real_randn_like = torch.rand, torch.randn_like
    torch.rand, torch.randn_like = uniform, normal_like

    # reference answer, for the self-check at the end
    reseed()
    with torch.no_grad():
        audio_ref, dur_ref = m.forward_with_tokens(input_ids, ref_s, 1.0)

    input_lengths = torch.full((1,), T, dtype=torch.long)
    pos = torch.arange(T).unsqueeze(0)
    text_mask = torch.gt(pos + 1, input_lengths.unsqueeze(1))

    reseed()      # same stream the reference answer consumed
    with torch.no_grad():
        dump("input_ids", input_ids.float(), as_int=True)

        bert_dur = m.bert(input_ids, attention_mask=(~text_mask).int())
        dump("bert", bert_dur[0].T)                       # [768, T]
        # per-stage dumps for localising a mismatch (embeddings, then each of the 12 layers)
        emb = m.bert.embeddings(input_ids)
        dump("emb", emb[0])                               # token-major [T, 768]
        enc_out = m.bert.encoder(emb, attention_mask=(~text_mask).int().float(),
                                 output_hidden_states=True)
        hidden_states = getattr(enc_out, "hidden_states", None)   # BaseModelOutput, not a tuple
        if hidden_states is None:
            print("  ! encoder did not return hidden_states")
        else:
            dump("pemb", hidden_states[0][0])          # projected embedding (== what C calls emb)
            for i, h in enumerate(hidden_states[1:], start=0):
                dump(f"l{i}", h[0])
            print(f"  layer hidden states: {len(hidden_states)-1}")

        d_en = m.bert_encoder(bert_dur).transpose(-1, -2)
        dump("denc", d_en[0])                             # [512, T]

        s = ref_s[:, 128:]
        dump("style", s[0])                               # [128] prosody style vector
        d = m.predictor.text_encoder(d_en, s, input_lengths, text_mask)
        dump("pred_tenc", d[0])

        x, _ = m.predictor.lstm(d)
        dump("lstm", x[0])

        dur_logits = m.predictor.duration_proj(x)         # [1,T,50]
        dump("dur_logits", dur_logits[0].T)               # [50, T]
        duration = torch.sigmoid(dur_logits).sum(-1)
        pred_dur = torch.round(duration).clamp(min=1).long().squeeze()
        dump("pred_dur", pred_dur.float().unsqueeze(0), as_int=True)
        print(f"    total frames = {int(pred_dur.sum())}  (80 fps -> "
              f"{int(pred_dur.sum())/80:.2f}s)")

        indices = torch.repeat_interleave(torch.arange(T), pred_dur)
        F = indices.shape[0]
        pred_aln_trg = torch.zeros((T, F))
        pred_aln_trg[indices, torch.arange(F)] = 1
        pred_aln_trg = pred_aln_trg.unsqueeze(0)

        en = d.transpose(-1, -2) @ pred_aln_trg
        dump("en", en[0])

        F0_pred, N_pred = m.predictor.F0Ntrain(en, s)
        dump("f0", F0_pred[0])
        dump("n", N_pred[0])

        t_en = m.text_encoder(input_ids, input_lengths, text_mask)
        dump("tenc", t_en[0])

        asr = t_en @ pred_aln_trg
        dump("asr", asr[0])

        audio = m.decoder(asr, F0_pred, N_pred, ref_s[:, :128]).squeeze()
        dump("audio", audio.unsqueeze(0))

    torch.rand, torch.randn_like = real_rand, real_randn_like

    # self-check: the hand-rolled path must reproduce KModel exactly
    n = min(audio.numel(), audio_ref.numel())
    a = audio[:n].double()
    b = audio_ref.squeeze()[:n].double()
    cos = float((a @ b) / (a.norm() * b.norm()))
    print(f"\nself-check hand-rolled vs KModel: cos {cos:.9f}  max|d| {float((a-b).abs().max()):.3e}"
          f"  (samples {n}, {n/24000:.2f}s @24k)")
    print(f"duration match: {torch.equal(pred_dur, dur_ref.squeeze())}")
    if cos < 0.999999:
        print("FAIL: hand-rolled path diverges from the reference; fix before porting")
        return 1
    print("OK: dumps are a valid parity target")
    return 0


if __name__ == "__main__":
    sys.exit(main())
