"""ts_ctc.py — star-augmented CTC Viterbi for the Tune Studio sung aligner.

The model has 31 output tokens and no word separator. ctc-forced-aligner appends a 32nd column of
zeros after the log-softmax, which in probability space is log(1.0) = 0 — an always-free token. That
column is `<star>` (id 31) and it is how word boundaries are expressed: targets are
    word0_letters, <star>, word1_letters, <star>, ...
so the aligner is free to spend any number of frames on the separator.

This module contains no ONNX and no audio — only the alignment over an emission matrix, so it can be
unit-tested against a hand-built emission matrix.
"""
from __future__ import annotations

import numpy as np

BLANK = 0
STAR = 31


def log_softmax(logits: np.ndarray) -> np.ndarray:
    x = logits - logits.max(axis=-1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=-1, keepdims=True))


def add_star_column(logits: np.ndarray) -> np.ndarray:
    """Append the free `<star>` column, matching ctc-forced-aligner."""
    z = np.zeros((logits.shape[0], 1), dtype=np.float32)
    aug = np.concatenate([logits.astype(np.float32), z], axis=1)
    lp = log_softmax(aug)
    lp[:, STAR] = 0.0                      # free token, exactly as the reference tool does
    return lp


def build_targets(words: list[str], vocab: dict[str, int]) -> tuple[list[int], list[int]]:
    """Return (target token ids, index of the star BEFORE each word) for star-separated words."""
    toks: list[int] = []
    word_first_token: list[int] = []
    for wi, w in enumerate(words):
        if wi:
            toks.append(STAR)
        word_first_token.append(len(toks))
        for ch in w.lower():
            if ch in vocab:
                toks.append(vocab[ch])
    return toks, word_first_token


def viterbi(logp: np.ndarray, toks: list[int]) -> tuple[list[int], np.ndarray]:
    """Standard CTC Viterbi with blank interleaving. Returns (state path, per-state score)."""
    T = logp.shape[0]
    S = len(toks)
    ext = [BLANK] * (2 * S + 1)
    for s, t in enumerate(toks):
        ext[2 * s + 1] = t
    L = len(ext)

    neg = np.float32(-1e30)
    alpha = np.full(L, neg, dtype=np.float32)
    alpha[0] = logp[0, BLANK]
    if L > 1:
        alpha[1] = logp[0, ext[1]]
    bp = np.zeros((T, L), dtype=np.int32)

    for t in range(1, T):
        prev = alpha
        stay = prev.copy()
        step = np.full(L, neg, dtype=np.float32)
        step[1:] = prev[:-1]
        skip = np.full(L, neg, dtype=np.float32)
        skip[2:] = prev[:-2]
        # a skip state is only legal for a token state whose label differs from the one two back
        legal = np.zeros(L, dtype=bool)
        for s in range(2, L):
            legal[s] = ext[s] != BLANK and ext[s] != ext[s - 2]
        skip = np.where(legal, skip, neg)
        cand = np.stack([stay, step, skip], axis=0)
        idx = cand.argmax(axis=0)
        alpha = cand[idx, np.arange(L)].astype(np.float32) + logp[t, np.array(ext)]
        bp[t] = idx

    end = L - 1 if alpha[L - 1] > alpha[L - 2] else L - 2
    path = [0] * T
    cur = end
    for t in range(T - 1, -1, -1):
        path[t] = cur
        cur -= int(bp[t, cur])
    return path, alpha


def token_spans(path: list[int], n_tokens: int) -> list[tuple[int, int]]:
    """First and last frame in which each target token index is visited (inclusive)."""
    spans = [(-1, -1)] * n_tokens
    for t, st in enumerate(path):
        if st == 0 or st % 2 == 0:
            continue                        # blank state
        s = (st - 1) // 2
        if s >= n_tokens:
            continue
        lo, hi = spans[s]
        spans[s] = (t if lo < 0 else min(lo, t), t)
    return spans


def selftest() -> int:
    """Hand-built emission matrix: 3 tokens on 5 frames must land on frames 1,2,3."""
    vocab = {"<blank>": 0, "a": 4, "b": 20}
    T = 5
    logits = np.zeros((T, 31), dtype=np.float32)
    logits[:, 0] = 0.0
    for f in (0, 4):                       # unambiguous blanks at both ends, or frame 0's tie wins
        logits[f, 0] = 12.0
    want = [(1, 4), (2, 20), (3, 4)]
    for f, tok in want:
        logits[f, tok] = 12.0
    lp = add_star_column(logits)
    toks, first = build_targets(["aba"], vocab)
    path, _ = viterbi(lp, toks)
    sp = token_spans(path, len(toks))
    ok = all(sp[s][0] == f for s, (f, _) in enumerate(want))
    print(f"selftest: tokens {len(toks)} first-token-index {first} spans {sp} -> {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(selftest())
